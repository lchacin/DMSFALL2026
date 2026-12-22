# DMSFALL2026
nyu database management system course

# eTrading Database Design and Application

## 1. Project Overview

The eTrading Database Design and Application is an end-to-end solution designed to support stock market monitoring and data-driven trading decisions.

The application combines structured financial market data and unstructured financial news using a hybrid database architecture consisting of Oracle Database and MongoDB.

Users can search for stocks and retrieve historical Open, High, Low, Close (OHLC) prices, trading volume, historical price charts, and an overall financial news sentiment score.

## 2. System Architecture

The solution uses two database technologies:

- **Oracle Database:** Stores structured financial information, organized into eight functional domains:
  - Market Data
  - Order Management
  - Execution and Trades
  - Portfolio and Account Management
  - Risk and Compliance
  - Platform Operations and Infrastructure
  - Clearing and Settlement
  - Trader and User Performance

- **MongoDB:** Stores unstructured financial news headlines and associated metadata in the `raw_financial_stock_news` collection.

Python integrates both databases and provides the application interface.

## 3. Main Application Features

The graphical interface, developed using Python Tkinter, provides:

- Stock ticker search.
- Latest available OHLC prices and trading volume.
- Historical closing price visualization using Matplotlib.
- Financial news retrieval from MongoDB.
- NLP-based sentiment analysis using a locally fine-tuned DistilBERT model.
- Overall market sentiment classification.

Sentiment classifications use the following thresholds:

| Average Score | Classification |
|---|---|
| Greater than +0.15 | Positive |
| -0.15 to +0.15 | Neutral |
| Less than -0.15 | Negative |

Sentiment scores are calculated in memory and are not written back into the raw MongoDB news collection.

## 4. Data Ingestion

Historical market data is provided through CSV files, with one file per supported security.

The application simulates market data ingestion by periodically inserting the next available record from each CSV file into Oracle Database.

A checkpoint file, `market_price_checkpoint.json`, tracks the reading position of each file, allowing the ingestion process to resume after application restarts.

Oracle MERGE operations help prevent duplicate market price records.

## 5. Technologies

| Technology | Purpose |
|---|---|
| Python | Application development |
| Oracle Database | Relational data storage |
| MongoDB | Unstructured news storage |
| Pandas | Data processing |
| PyTorch | Machine learning |
| Hugging Face Transformers | NLP sentiment analysis |
| Tkinter | Graphical user interface |
| Matplotlib | Data visualization |

## 6. Project Structure

```text
eTrading-Database-Design/
│
├── eTradingApplication.py
├── SentimentModel.py
├── market_price_csvs/
├── my_tweet_sentiment_model/
├── market_price_checkpoint.json
├── database/
└── README.md
```

## 7. Configuration and Execution

Install the required Python dependencies:

```bash
pip install pandas oracledb pymongo torch transformers matplotlib
```

Configure the following environment variables:

```text
ORACLE_USER=your_oracle_username
ORACLE_PASSWORD=your_oracle_password
ORACLE_DSN=localhost:1521/FREEPDB1

MONGO_URI=your_mongodb_connection_string
```

Ensure Oracle Database and MongoDB are running, the required database schemas and collections exist, and the CSV files and trained sentiment model are available.

Run the application:

```bash
python eTradingApplication.py
```

## 8. Scope and Limitations

This project represents a Minimum Viable Product (MVP) of an electronic trading database and market monitoring application.

Market data ingestion is simulated using historical CSV datasets rather than a live exchange feed. The application provides market information and sentiment analysis but does not execute actual stock trades.

## 9. Conclusion

The project demonstrates the integration of relational and NoSQL databases to support an electronic trading platform. By combining financial market data, news collection, sentiment analysis, and interactive visualization, the application provides traders with a consolidated view of stock performance and market sentiment.
