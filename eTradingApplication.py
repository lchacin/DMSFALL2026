import os
import json
import tempfile
import tkinter as tk
from tkinter import messagebox
from datetime import datetime

import pandas as pd
import oracledb
import torch

from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError
from bson import json_util

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

TICKER = "AAPL"

MODEL_PATH = "./my_tweet_sentiment_model"

# All paths are relative to the folder containing this script.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_DIR = os.path.join(
    BASE_DIR,
    "market_price_csvs"
)

JSON_DIR = os.path.join(
    BASE_DIR,
    "market_sentiment_jsons"
)

CHECKPOINT_PATH = os.path.join(
    BASE_DIR,
    "market_price_checkpoint.json"
)

# The 13 CSV files that provide the historical market data.
CSV_FILES = {
    "AAPL": "AAPL_10yr_market_price.csv",
    "AMZN": "AMZN_10yr_market_price.csv",
    "BAC": "BAC_10yr_market_price.csv",
    "DIS": "DIS_10yr_market_price.csv",
    "GOOGL": "GOOGL_10yr_market_price.csv",
    "JNJ": "JNJ_10yr_market_price.csv",
    "JPM": "JPM_10yr_market_price.csv",
    "KO": "KO_10yr_market_price.csv",
    "MSFT": "MSFT_10yr_market_price.csv",
    "NFLX": "NFLX_10yr_market_price.csv",
    "NVDA": "NVDA_10yr_market_price.csv",
    "TSLA": "TSLA_10yr_market_price.csv",
    "V": "V_10yr_market_price.csv"
}

# The 13 JSON files that provide the incoming financial news.
JSON_FILES = {
    "AAPL": "AAPL_synthetic_news.json",
    "AMZN": "AMZN_synthetic_news.json",
    "BAC": "BAC_synthetic_news.json",
    "DIS": "DIS_synthetic_news.json",
    "GOOGL": "GOOGL_synthetic_news.json",
    "JNJ": "JNJ_synthetic_news.json",
    "JPM": "JPM_synthetic_news.json",
    "KO": "KO_synthetic_news.json",
    "MSFT": "MSFT_synthetic_news.json",
    "NFLX": "NFLX_synthetic_news.json",
    "NVDA": "NVDA_synthetic_news.json",
    "TSLA": "TSLA_synthetic_news.json",
    "V": "V_synthetic_news.json"
}

# Insert one new market record and one new news object
# for each stock every five seconds.
REFRESH_INTERVAL = 5_000

# Number of previous headline predictions used to calculate sentiment.
SENTIMENT_WINDOW = 10

# Oracle configuration
ORACLE_USER = os.environ.get("ORACLE_USER")
ORACLE_PASSWORD = os.environ.get("ORACLE_PASSWORD")
ORACLE_DSN = os.environ.get(
    "ORACLE_DSN",
    "localhost:1521/FREEPDB1"
)

# MongoDB configuration
MONGO_URI = os.environ.get("MONGO_URI")

DB_NAME = "MarketSentiment"

# Collection containing raw financial news.
# This is separate from the analyst-labelled training collection.
RAW_COLLECTION_NAME = "raw_financial_stock_news"


# =====================================================
# 2. LOAD TRAINED NLP MODEL
# =====================================================

print("Loading sentiment model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()

print("Sentiment model loaded.")


def predict_sentiment(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=64
    )

    with torch.no_grad():

        outputs = model(**inputs)

    # logits are the raw numerical predictions produced by the model.
    # We extract the predicted sentiment score.
    return outputs.logits.squeeze().item()


# =====================================================
# 3. MONGODB CONNECTION
# =====================================================

raw_news_collection = None

mongo_client = None

if MONGO_URI:

    try:

        # The MongoClient will allow our Python application
        # to communicate with the MongoDB server.
        mongo_client = MongoClient(
            MONGO_URI,  # the MongoDB connection address
            serverSelectionTimeoutMS=3000  # wait up to 3 seconds for server selection
        )

        mongo_client.admin.command("ping")  # we verify the connection

        # We select the database and the raw news collection.
        raw_news_collection = mongo_client[DB_NAME][
            RAW_COLLECTION_NAME
        ]

        print("Connected to MongoDB.")

    except Exception as e:

        print("MongoDB connection failed:", e)


# =====================================================
# 4. SENTIMENT AGGREGATION
# =====================================================

# Store the latest sentiment predictions for each ticker.
# Only the most recent 10 predictions are retained.
recent_sentiment_scores = {
    ticker: []
    for ticker in JSON_FILES
}


def get_sentiment(ticker):

    # Retrieve the previously calculated sentiment predictions
    # for the selected ticker.
    scores = recent_sentiment_scores.get(ticker, [])

    if not scores:

        return None, 0

    # Calculate the rolling average using the available scores.
    # If fewer than 10 headlines have been processed, use all of them.
    average_sentiment = sum(scores) / len(scores)

    # Return the average sentiment score and the number
    # of predictions currently included in the rolling window.
    return (
        average_sentiment,
        len(scores)
    )


# =====================================================
# 5. ORACLE DATABASE CONNECTION
# =====================================================

def get_oracle_connection():

    if not ORACLE_USER or not ORACLE_PASSWORD:

        raise ValueError(
            "Oracle credentials are missing. "
            "Configure ORACLE_USER and ORACLE_PASSWORD."
        )

    # connect to the Oracle eTrading database
    connection = oracledb.connect(
        user=ORACLE_USER,
        password=ORACLE_PASSWORD,
        dsn=ORACLE_DSN
    )

    return connection


# =====================================================
# 6. LOAD CSV MARKET DATA, JSON NEWS AND CHECKPOINT
# =====================================================

CSV_DATA = {}

JSON_DATA = {}

# Each value represents the next row that should be read
# from the corresponding CSV file. Row numbering starts at zero.
next_row_to_read = {
    ticker: 0
    for ticker in CSV_FILES
}

# Each value represents the next news object that should be read
# from the corresponding JSON file. Object numbering starts at zero.
next_news_row_to_read = {
    ticker: 0
    for ticker in JSON_FILES
}


def load_csv_market_data():

    # Read all 13 CSV files once when the application starts.
    # The data is kept in memory, while the checkpoint records
    # which row should be processed during the next update cycle.

    required_columns = [
        "TradingDate",
        "OpenPrice",
        "HighPrice",
        "LowPrice",
        "ClosePrice",
        "Volume",
        "DataSource",
        "Currency"
    ]

    for ticker, filename in CSV_FILES.items():

        csv_path = os.path.join(CSV_DIR, filename)

        if not os.path.isfile(csv_path):

            raise FileNotFoundError(
                f"CSV file not found: {csv_path}"
            )

        data = pd.read_csv(csv_path)

        missing_columns = [
            column
            for column in required_columns
            if column not in data.columns
        ]

        if missing_columns:

            raise ValueError(
                f"{filename} is missing columns: {missing_columns}"
            )

        # Convert the CSV trading dates into Python datetime values.
        data["TradingDate"] = pd.to_datetime(
            data["TradingDate"],
            errors="raise"
        )

        CSV_DATA[ticker] = data

        print(
            f"Loaded {len(data)} rows for {ticker} from {filename}."
        )


def load_json_news_data():

    # Read all 13 JSON files once when the application starts.
    # The data is kept in memory, while the checkpoint records
    # which object should be processed during the next update cycle.

    for ticker, filename in JSON_FILES.items():

        json_path = os.path.join(JSON_DIR, filename)

        if not os.path.isfile(json_path):

            raise FileNotFoundError(
                f"JSON file not found: {json_path}"
            )

        with open(
            json_path,
            "r",
            encoding="utf-8"
        ) as json_file:

            news_objects = json.load(json_file)

        if not isinstance(news_objects, list):

            raise ValueError(
                f"{filename} must contain a JSON array of news objects."
            )

        # The JSON files are ordered newest-to-oldest.
        # Reverse them so that news is processed oldest-to-newest,
        # matching the chronological order of the OHLC CSV files.
        news_objects.reverse()

        JSON_DATA[ticker] = news_objects

        print(
            f"Loaded {len(news_objects)} news objects for {ticker} "
            f"from {filename}."
        )


def load_checkpoint():

    global next_row_to_read
    global next_news_row_to_read
    global recent_sentiment_scores

    if not os.path.isfile(CHECKPOINT_PATH):

        # On the first run, start reading each CSV and JSON file
        # from its first row or object.
        next_row_to_read = {
            ticker: 0
            for ticker in CSV_FILES
        }

        next_news_row_to_read = {
            ticker: 0
            for ticker in JSON_FILES
        }

        recent_sentiment_scores = {
            ticker: []
            for ticker in JSON_FILES
        }

        print(
            "No checkpoint found. Starting from the first "
            "CSV rows and JSON objects."
        )

        return False

    with open(
        CHECKPOINT_PATH,
        "r",
        encoding="utf-8"
    ) as checkpoint_file:

        checkpoint = json.load(checkpoint_file)

    saved_rows = checkpoint.get(
        "next_row_to_read",
        {}
    )

    saved_news_rows = checkpoint.get(
        "next_news_row_to_read",
        {}
    )

    saved_sentiment_scores = checkpoint.get(
        "recent_sentiment_scores",
        {}
    )

    for ticker in CSV_FILES:

        row_number = int(
            saved_rows.get(ticker, 0)
        )

        if row_number < 0 or row_number > len(CSV_DATA[ticker]):

            raise ValueError(
                f"Invalid checkpoint position for {ticker}: {row_number}"
            )

        next_row_to_read[ticker] = row_number

    for ticker in JSON_FILES:

        row_number = int(
            saved_news_rows.get(ticker, 0)
        )

        if row_number < 0 or row_number > len(JSON_DATA[ticker]):

            raise ValueError(
                f"Invalid news checkpoint position for {ticker}: {row_number}"
            )

        next_news_row_to_read[ticker] = row_number

        # Restore the latest sentiment predictions from the checkpoint.
        # Keep only the most recent 10 scores.
        scores = saved_sentiment_scores.get(ticker, [])

        recent_sentiment_scores[ticker] = [
            float(score)
            for score in scores[-SENTIMENT_WINDOW:]
        ]

    print(
        "Checkpoint loaded successfully:",
        next_row_to_read
    )

    print(
        "News checkpoint loaded successfully:",
        next_news_row_to_read
    )

    return True


def save_checkpoint():

    # Save both market data and news processing positions.
    # Also save the rolling sentiment predictions so that
    # the GUI can continue calculating the correct average
    # after the application restarts.

    checkpoint = {
        "next_row_to_read": next_row_to_read,
        "next_news_row_to_read": next_news_row_to_read,
        "recent_sentiment_scores": recent_sentiment_scores
    }

    # Write to a temporary file first so that an interrupted write
    # does not leave the main checkpoint file partially written.
    file_descriptor, temporary_path = tempfile.mkstemp(
        prefix="market_price_checkpoint_",
        suffix=".tmp",
        dir=BASE_DIR
    )

    try:

        with os.fdopen(
            file_descriptor,
            "w",
            encoding="utf-8"
        ) as temporary_file:

            json.dump(
                checkpoint,
                temporary_file,
                indent=4
            )

        os.replace(
            temporary_path,
            CHECKPOINT_PATH
        )

    finally:

        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def get_security_ids():

    connection = get_oracle_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT SecurityID, UPPER(Ticker)
            FROM SECURITY
            WHERE UPPER(Ticker) IN (
                'AAPL', 'AMZN', 'BAC', 'DIS', 'GOOGL', 'JNJ',
                'JPM', 'KO', 'MSFT', 'NFLX', 'NVDA', 'TSLA', 'V'
            )
            """
        )

        rows = cursor.fetchall()

        security_ids = {
            ticker: int(security_id)
            for security_id, ticker in rows
        }

        missing_tickers = [
            ticker
            for ticker in CSV_FILES
            if ticker not in security_ids
        ]

        if missing_tickers:

            raise ValueError(
                "The following securities were not found in SECURITY: "
                f"{missing_tickers}"
            )

        # The deterministic MarketPriceID calculation below requires
        # the 13 securities to have SecurityID values from 1 through 13.
        if set(security_ids.values()) != set(range(1, 14)):

            raise ValueError(
                "The 13 securities must have SecurityID values 1 through 13. "
                f"Found: {security_ids}"
            )

        cursor.close()

        return security_ids

    finally:

        connection.close()


SECURITY_IDS = {}


def validate_market_price_startup(checkpoint_exists):

    # If there is no checkpoint, this is treated as a fresh simulation.
    # Do not silently mix the new simulation with old MARKET_PRICE rows.
    # The user should clear MARKET_PRICE once before the first run.

    if checkpoint_exists:
        return

    connection = get_oracle_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            "SELECT COUNT(*) FROM MARKET_PRICE"
        )

        existing_count = cursor.fetchone()[0]

        cursor.close()

        if existing_count > 0:

            raise RuntimeError(
                "MARKET_PRICE already contains records, but no checkpoint "
                "was found. For a fresh simulation, back up and clear the "
                "MARKET_PRICE table, then restart the application. "
                "The script will not delete existing database records."
            )

    finally:

        connection.close()


# =====================================================
# 7. INSERT THE NEXT MARKET PRICE RECORDS
# =====================================================

def insert_next_market_prices():

    global next_row_to_read

    connection = get_oracle_connection()

    # Work with a temporary copy. The checkpoint is advanced only
    # after the complete Oracle transaction has committed successfully.
    updated_positions = next_row_to_read.copy()

    records_to_insert = []
    processed_tickers = []

    try:

        for ticker, data in CSV_DATA.items():

            row_number = next_row_to_read[ticker]

            # If this CSV has no more rows, skip it.
            if row_number >= len(data):
                continue

            row = data.iloc[row_number]

            security_id = SECURITY_IDS[ticker]

            # Generate globally unique IDs beginning at 1.
            # SecurityID 1-13 identifies the stock within each CSV row batch.
            # For example, row 0 receives IDs 1-13; row 1 receives 14-26.
            market_price_id = (
                row_number * len(CSV_FILES) + security_id
            )

            trading_date = row["TradingDate"].to_pydatetime()

            open_price = float(row["OpenPrice"])
            high_price = float(row["HighPrice"])
            low_price = float(row["LowPrice"])
            close_price = float(row["ClosePrice"])
            volume = int(row["Volume"])

            data_source = (
                str(row["DataSource"])
                if pd.notna(row["DataSource"])
                else "CSV"
            )

            currency = (
                str(row["Currency"]).strip()
                if pd.notna(row["Currency"])
                else "USD"
            )

            records_to_insert.append((
                market_price_id,
                security_id,
                trading_date,
                open_price,
                high_price,
                low_price,
                close_price,
                volume,
                data_source,
                currency
            ))

            updated_positions[ticker] = row_number + 1
            processed_tickers.append(ticker)

        if not records_to_insert:

            print("All CSV files have reached the end of their data.")
            return False

        cursor = connection.cursor()

        # MERGE makes a replay safe if Oracle committed successfully
        # but the application stopped before saving the checkpoint.
        # The deterministic MarketPriceID identifies the same CSV row.
        cursor.executemany(
            """
            MERGE INTO MARKET_PRICE target
            USING (
                SELECT
                    :1 AS MarketPriceID,
                    :2 AS SECURITY_SecurityID,
                    :3 AS TradingDate,
                    :4 AS OpenPrice,
                    :5 AS HighPrice,
                    :6 AS LowPrice,
                    :7 AS ClosePrice,
                    :8 AS Volume,
                    :9 AS DataSource,
                    :10 AS Currency
                FROM dual
            ) source
            ON (target.MarketPriceID = source.MarketPriceID)
            WHEN NOT MATCHED THEN
                INSERT (
                    MarketPriceID,
                    SECURITY_SecurityID,
                    TradingDate,
                    OpenPrice,
                    HighPrice,
                    LowPrice,
                    ClosePrice,
                    Volume,
                    DataSource,
                    Currency
                )
                VALUES (
                    source.MarketPriceID,
                    source.SECURITY_SecurityID,
                    source.TradingDate,
                    source.OpenPrice,
                    source.HighPrice,
                    source.LowPrice,
                    source.ClosePrice,
                    source.Volume,
                    source.DataSource,
                    source.Currency
                )
            """,
            records_to_insert
        )

        connection.commit()
        cursor.close()

        # Advance and persist the checkpoint only after Oracle commits.
        next_row_to_read = updated_positions
        save_checkpoint()

        print(
            f"Inserted/confirmed {len(records_to_insert)} market price "
            f"records at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
            f"for: {', '.join(processed_tickers)}"
        )

        return True

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()


# =====================================================
# 8. INSERT THE NEXT NEWS OBJECTS AND UPDATE SENTIMENT
# =====================================================

def process_next_news():

    global next_news_row_to_read
    global recent_sentiment_scores

    if raw_news_collection is None:

        raise ConnectionError(
            "MongoDB is not connected. News cannot be inserted."
        )

    # Work with temporary copies. The checkpoint and rolling
    # sentiment scores are updated only after the batch
    # has been processed successfully.
    updated_positions = next_news_row_to_read.copy()

    updated_scores = {
        ticker: scores.copy()
        for ticker, scores in recent_sentiment_scores.items()
    }

    processed_tickers = []

    for ticker, news_objects in JSON_DATA.items():

        row_number = next_news_row_to_read[ticker]

        # If this JSON file has no more objects, skip it.
        if row_number >= len(news_objects):
            continue

        # Retrieve the next news object for this ticker.
        news_object = news_objects[row_number]

        headline = news_object.get("headline")

        if not headline:

            raise ValueError(
                f"News object {row_number} for {ticker} "
                "does not contain a headline."
            )

        # -------------------------------------------------
        # PREDICT SENTIMENT USING THE TRAINED MODEL
        # -------------------------------------------------

        # Obtain the sentiment prediction for this headline.
        score = predict_sentiment(headline)

        # -------------------------------------------------
        # INSERT THE ORIGINAL NEWS OBJECT INTO MONGODB
        # -------------------------------------------------

        # Convert MongoDB Extended JSON fields such as $oid and $date
        # into their corresponding BSON Python objects.
        #
        # This ensures that MongoDB stores _id as an ObjectId
        # and published_at/fetched_at as actual datetime values.

        mongo_document = json_util.loads(
            json.dumps(news_object)
        )

        try:

            raw_news_collection.insert_one(
                mongo_document
            )

        except DuplicateKeyError:

            # If the previous execution inserted this document
            # but stopped before saving the checkpoint, the same
            # document will be encountered again.
            #
            # Its deterministic _id prevents duplicate insertion.
            print(
                f"News object already exists in MongoDB: {ticker}"
            )

        # -------------------------------------------------
        # UPDATE THE ROLLING SENTIMENT WINDOW
        # -------------------------------------------------

        # Add the new prediction to the ticker's score history.
        updated_scores[ticker].append(score)

        # Retain only the latest 10 predictions.
        updated_scores[ticker] = updated_scores[ticker][
            -SENTIMENT_WINDOW:
        ]

        # Advance the position for this ticker.
        updated_positions[ticker] = row_number + 1

        processed_tickers.append(ticker)

    if not processed_tickers:

        print("All JSON files have reached the end of their data.")

        return False

    # Update the in-memory positions and sentiment scores.
    next_news_row_to_read = updated_positions
    recent_sentiment_scores = updated_scores

    # Persist the updated positions and rolling sentiment scores.
    save_checkpoint()

    print(
        f"Processed {len(processed_tickers)} news objects at "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
        f"for: {', '.join(processed_tickers)}"
    )

    return True


# =====================================================
# 9. RETRIEVE STOCK DATA FROM ORACLE
# =====================================================

def get_stock_data(ticker):

    connection = None

    try:

        connection = get_oracle_connection()

        # the cursor object will allow us to execute SQL statements
        # within the Python script via the database driver oracledb
        cursor = connection.cursor()

        # -------------------------------------------------
        # QUERY 1: FIND SECURITY USING ITS TICKER
        # -------------------------------------------------

        # obtain the securityid, ticker, company name and currency
        # of the company of the provided ticker
        # the ticker is passed to the SQL query using the :ticker bind variable.
        cursor.execute(
            """
            SELECT
                SecurityID,
                Ticker,
                CompanyName,
                Currency
            FROM SECURITY
            WHERE UPPER(Ticker) = :ticker
            """,
            ticker=ticker
        )

        security = cursor.fetchone()  # obtain the information of a matching record as a tuple

        if security is None:

            raise ValueError(
                f"Ticker '{ticker}' was not found "
                "in the SECURITY relation."
            )

        security_id = security[0]
        company_name = security[2]
        currency = security[3].strip() if security[3] else "USD"

        print(
            f"Security found: {company_name} "
            f"(SecurityID: {security_id})"
        )

        # -------------------------------------------------
        # QUERY 2: RETRIEVE ALL MARKET PRICES INSERTED SO FAR
        # -------------------------------------------------

        # The CSV records are progressively inserted into Oracle.
        # Therefore, this query returns only the data processed so far.
        cursor.execute(
            """
            SELECT
                MarketPriceID,
                TradingDate,
                OpenPrice,
                HighPrice,
                LowPrice,
                ClosePrice,
                Volume,
                Currency
            FROM MARKET_PRICE
            WHERE SECURITY_SecurityID = :security_id
            ORDER BY TradingDate ASC, MarketPriceID ASC
            """,
            security_id=security_id
        )

        records = cursor.fetchall()  # now we get all the records matching the query, not just the first one.

        if not records:

            raise ValueError(
                f"No market price records found for {ticker}."
            )

        # Convert the OHLC records into a Pandas DataFrame
        columns = [
            "MarketPriceID",
            "TradingDate",
            "OpenPrice",
            "HighPrice",
            "LowPrice",
            "ClosePrice",
            "Volume",
            "Currency"
        ]

        data = pd.DataFrame(
            records,
            columns=columns
        )

        # Convert TradingDate into a datetime index
        data["TradingDate"] = pd.to_datetime(
            data["TradingDate"]
        )

        data = data.set_index("TradingDate")

        # Latest market price record
        latest = data.iloc[-1]

        cursor.close()

        # return the dataframe with the OHLC prices, the latest market
        # price, the company name and the currency
        return data, latest, company_name, currency

    finally:

        if connection is not None:

            connection.close()  # close the connection to the database


# =====================================================
# 10. GUI INITIALIZATION
# =====================================================

root = tk.Tk()  # create the main GUI application window

root.title("E-Trading Market Dashboard")
root.geometry("1450x850")
root.minsize(1100, 700)

BG = "#111827"
PANEL = "#1F2937"
TEXT = "#F9FAFB"
GREEN = "#10B981"
RED = "#EF4444"
MUTED = "#9CA3AF"

root.configure(bg=BG)  # make the background color black

# Current selected ticker
current_ticker = tk.StringVar(value=TICKER)  # create Tkinter variable to hold a string. We'll link it to the ticker entry in the GUI

# Track scheduled refresh
refresh_job = None


# =====================================================
# 11. HEADER
# =====================================================

header = tk.Frame(root, bg=BG)  # create a container inside the GUI window to group related widgets together.

header.pack(fill="x", pady=15)  # we expand the header horizontally to fill the entire width of the window and add vertical padding of 15 pixels.


title = tk.Label(
    header,
    text="APPLE INC. | AAPL",
    font=("Arial", 25, "bold"),
    bg=BG,
    fg=TEXT
)

title.pack()


subtitle = tk.Label(
    header,
    text="E-TRADING MARKET DASHBOARD",
    font=("Arial", 10),
    bg=BG,
    fg=MUTED
)

subtitle.pack(pady=5)


# =====================================================
# 12. TICKER SEARCH BAR
# =====================================================

search_frame = tk.Frame(
    root,
    bg=BG
)

search_frame.pack(pady=10)


tk.Label(
    search_frame,
    text="Stock Ticker:",
    font=("Arial", 12, "bold"),
    bg=BG,
    fg=TEXT
).pack(side="left", padx=8)

# tk.Entry allows us to create a text input field
ticker_entry = tk.Entry(
    search_frame,
    textvariable=current_ticker,  # this will allow us to link the input with the ticker variable
    font=("Arial", 13),
    width=12,
    justify="center"
)

ticker_entry.pack(side="left", padx=8)  # place the search bar to the left of the parent frame and add horizontal padding of 8 pixels.


# =====================================================
# 13. THREE MAIN PANELS
# =====================================================

main = tk.Frame(root, bg=BG)

main.pack(
    fill="both",
    expand=True,
    padx=15,
    pady=10
)

main.columnconfigure(0, weight=1)
main.columnconfigure(1, weight=3)
main.columnconfigure(2, weight=1)

main.rowconfigure(0, weight=1)


# =====================================================
# LEFT PANEL: OHLC
# =====================================================

left_panel = tk.Frame(
    main,
    bg=PANEL,
    padx=15,
    pady=20
)

left_panel.grid(
    row=0,
    column=0,
    sticky="nsew",
    padx=6
)


tk.Label(
    left_panel,
    text="PRICE INFORMATION",
    font=("Arial", 12, "bold"),
    bg=PANEL,
    fg=TEXT
).pack(pady=(0, 25))


ohlc_labels = {}

for field in ["Date", "Open", "High", "Low", "Close", "Volume"]:

    tk.Label(
        left_panel,
        text=field,
        font=("Arial", 11),
        bg=PANEL,
        fg=MUTED
    ).pack(anchor="w", pady=(12, 3))

    value = tk.Label(
        left_panel,
        text="Loading...",
        font=("Arial", 16, "bold"),
        bg=PANEL,
        fg=TEXT
    )

    value.pack(anchor="w")

    ohlc_labels[field] = value


# =====================================================
# MIDDLE PANEL: PRICE CHART
# =====================================================

middle_panel = tk.Frame(
    main,
    bg=PANEL,
    padx=10,
    pady=15
)

middle_panel.grid(
    row=0,
    column=1,
    sticky="nsew",
    padx=6
)


chart_title = tk.Label(
    middle_panel,
    text="HISTORICAL CLOSING PRICES",
    font=("Arial", 13, "bold"),
    bg=PANEL,
    fg=TEXT
)

chart_title.pack(pady=5)


plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(8, 5))

fig.patch.set_facecolor(PANEL)
ax.set_facecolor(PANEL)

ax.set_xlabel("Date", color=TEXT)
ax.set_ylabel("Price", color=TEXT)

fig.tight_layout()

chart = FigureCanvasTkAgg(
    fig,
    master=middle_panel
)

chart.get_tk_widget().pack(
    fill="both",
    expand=True
)


# =====================================================
# RIGHT PANEL: SENTIMENT
# =====================================================

right_panel = tk.Frame(
    main,
    bg=PANEL,
    padx=15,
    pady=20
)

right_panel.grid(
    row=0,
    column=2,
    sticky="nsew",
    padx=6
)


tk.Label(
    right_panel,
    text="MARKET SENTIMENT",
    font=("Arial", 12, "bold"),
    bg=PANEL,
    fg=TEXT
).pack(pady=(0, 30))


sentiment_value = tk.Label(
    right_panel,
    text="Loading...",
    font=("Arial", 32, "bold"),
    bg=PANEL,
    fg=GREEN
)

sentiment_value.pack(pady=10)


sentiment_description = tk.Label(
    right_panel,
    text="Calculating...",
    font=("Arial", 13, "bold"),
    bg=PANEL,
    fg=GREEN
)

sentiment_description.pack(pady=10)


tk.Label(
    right_panel,
    text="Based on recent financial news",
    font=("Arial", 9),
    bg=PANEL,
    fg=MUTED
).pack(pady=15)


news_count = tk.Label(
    right_panel,
    text="Analyzed headlines: 0",
    font=("Arial", 10),
    bg=PANEL,
    fg=TEXT
)

news_count.pack(pady=5)


# =====================================================
# 14. UPDATE DASHBOARD
# =====================================================

def update_dashboard(show_error=True):

    ticker = current_ticker.get().strip().upper()  # get the ticker string. no need for global since we are not modifying the variable, just reading it.

    if not ticker:

        if show_error:
            messagebox.showerror(
                "Invalid Ticker",
                "Please enter a stock ticker."
            )

        return False

    current_ticker.set(ticker)

    try:

        # -------------------------------------------------
        # FETCH STOCK INFORMATION FROM ORACLE
        # -------------------------------------------------

        # store the pandas data frame with the OHLC information,
        # the latest price record, the company name and the currency
        # of the stock in variables
        data, latest, company_name, currency = get_stock_data(
            ticker
        )

        # Update header
        title.config(
            text=f"{company_name.upper()} | {ticker}"
        )

        # -------------------------------------------------
        # UPDATE OHLC PANEL
        # -------------------------------------------------

        price_fields = {
            "Open": "OpenPrice",
            "High": "HighPrice",
            "Low": "LowPrice",
            "Close": "ClosePrice"
        }

        for display_field, database_field in price_fields.items():

            value = float(latest[database_field])

            ohlc_labels[display_field].config(
                text=f"{currency} {value:,.2f}"
            )

        ohlc_labels["Volume"].config(
            text=f"{int(latest['Volume']):,}"
        )

        ohlc_labels["Date"].config(
            text=f"{latest.name.strftime('%m/%d/%Y')}"
        )

        # -------------------------------------------------
        # UPDATE HISTORICAL CLOSING PRICE GRAPH
        # -------------------------------------------------

        ax.clear()

        ax.plot(
            data.index,
            data["ClosePrice"].astype(float),
            color=GREEN,
            linewidth=2
        )

        ax.set_title(
            f"{ticker} - Historical Closing Prices",
            color=TEXT
        )

        ax.set_xlabel("Date", color=TEXT)
        ax.set_ylabel(f"Price ({currency})", color=TEXT)

        ax.grid(alpha=0.2)  # display a grid in the background of the chart with 20% opacity

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%m/%d/%Y")
        )

        fig.autofmt_xdate()

        chart.draw()

        # -------------------------------------------------
        # UPDATE SENTIMENT PANEL FROM THE ROLLING WINDOW
        # -------------------------------------------------

        # Get the rolling sentiment score for the selected ticker.
        # The score is calculated using the latest 10 headline predictions.
        # If fewer than 10 headlines have been processed, all available
        # predictions are used to calculate the average.

        score, count = get_sentiment(ticker)

        if score is not None:

            sentiment_value.config(
                text=f"{score:+.3f}"
            )

            if score > 0.15:

                description = "POSITIVE"
                color = GREEN

            elif score < -0.15:

                description = "NEGATIVE"
                color = RED

            else:

                description = "NEUTRAL"
                color = MUTED

            sentiment_value.config(fg=color)

            sentiment_description.config(
                text=description,
                fg=color
            )

            news_count.config(
                text=f"Headlines in rolling window: {count}"
            )

        else:

            sentiment_value.config(text="N/A")

            sentiment_description.config(
                text="No sentiment data",
                fg=MUTED
            )

            news_count.config(
                text="Headlines in rolling window: 0"
            )

        print(
            f"{ticker} dashboard updated: {datetime.now()}"
        )

        return True

    except Exception as e:

        if show_error:
            messagebox.showerror(
                "Dashboard Error",
                f"Could not load {ticker}.\n\n{e}"
            )

        print("Dashboard update failed:", e)

        return False


# =====================================================
# 15. MARKET DATA AND SENTIMENT UPDATE CYCLE
# =====================================================

def market_data_update_cycle():

    global refresh_job

    try:

        # -------------------------------------------------
        # UPDATE ORACLE MARKET DATA
        # -------------------------------------------------

        # Read the next CSV row for each stock and insert the
        # corresponding 13 records into the Oracle MARKET_PRICE relation.
        more_market_data = insert_next_market_prices()

        # -------------------------------------------------
        # UPDATE MONGODB NEWS AND SENTIMENT
        # -------------------------------------------------

        # Read the next JSON object for each stock.
        # Predict its sentiment, insert it into MongoDB,
        # and update the rolling sentiment window.
        more_news_data = process_next_news()

        # -------------------------------------------------
        # REFRESH THE GUI
        # -------------------------------------------------

        # Refresh the selected stock's OHLC panel and chart using Oracle.
        # The sentiment panel uses the rolling average calculated above.
        update_dashboard(show_error=False)

        if not more_market_data and not more_news_data:

            print(
                "Market data and sentiment simulations completed. "
                "No more CSV rows or JSON objects remain."
            )

            refresh_job = None
            return

    except Exception as e:

        print("Market data update failed:", e)

        messagebox.showerror(
            "Market Data Update Error",
            "The five-second market data update failed.\n\n"
            f"{e}\n\nThe application will try again in five seconds."
        )

    # Schedule the next update five seconds from now.
    refresh_job = root.after(
        REFRESH_INTERVAL,
        market_data_update_cycle
    )


# =====================================================
# 16. SEARCH BUTTON
# =====================================================

def search_stock():

    # Searching for another ticker only changes the displayed stock.
    # It does not consume another row from the CSV files or JSON files.
    update_dashboard()


search_button = tk.Button(
    search_frame,
    text="Search",
    font=("Arial", 11, "bold"),
    bg=GREEN,
    fg="white",
    activebackground="#059669",
    activeforeground="white",
    relief="flat",
    padx=15,
    pady=5,
    command=search_stock  # specify the function to be called when the button is clicked
)

search_button.pack(side="left", padx=8)


# Press Enter to search
ticker_entry.bind(
    "<Return>",
    lambda event: search_stock()
)


# =====================================================
# 17. START APPLICATION
# =====================================================

def close_application():

    global mongo_client

    if refresh_job is not None:

        root.after_cancel(refresh_job)

    if mongo_client is not None:

        mongo_client.close()

    root.destroy()


root.protocol(
    "WM_DELETE_WINDOW",
    close_application
)


# Load the CSV and JSON data and restore the last processed positions.
try:

    load_csv_market_data()

    load_json_news_data()

    checkpoint_exists = load_checkpoint()

    # Find the SecurityID associated with each ticker in Oracle.
    SECURITY_IDS = get_security_ids()

    # Do not accidentally append this simulation to an old market dataset.
    validate_market_price_startup(checkpoint_exists)

    # MongoDB is required because every incoming news object
    # must be inserted into the raw financial news collection.
    if raw_news_collection is None:

        raise ConnectionError(
            "MongoDB is not connected. "
            "Configure MONGO_URI before starting the application."
        )

    print("Market data and sentiment sources initialized.")

    # The first batch is processed immediately. Subsequent batches
    # are processed every five seconds by market_data_update_cycle().
    market_data_update_cycle()

except Exception as e:

    messagebox.showerror(
        "Application Startup Error",
        f"Could not initialize the market data simulation.\n\n{e}"
    )

    print("Application startup failed:", e)

root.mainloop()
