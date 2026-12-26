\# 🌙 Zippto Night Owl Analytics



\## Business Performance and Experiment Analysis



\### Project Overview

Zippto Night Owl Analytics is a data analytics project designed to evaluate late-night food delivery performance, customer behavior, operational costs, and free-delivery experiment results.



The project uses Python, Pandas, NumPy, SciPy, Plotly, and Streamlit to generate business insights and support data-driven decisions.



\### Objectives

\- Analyze delivered orders and data quality.

\- Evaluate night-time versus daytime performance.

\- Calculate contribution margin and operational costs.

\- Understand customer repeat behavior and refund rates.

\- Measure the impact of a free-delivery experiment.

\- Identify opportunities to improve night-time profitability.



\### Key Findings



| Metric | Result |

|---|---:|

| Cleaned delivered orders | 316,981 |

| Net GMV since launch | ₹9.51 crore |

| Night order share | 16.89% |

| Night AOV | ₹475.08 |

| Day AOV | ₹575.30 |

| Night contribution margin/order | -₹22.78 |

| Day contribution margin/order | ₹97.17 |

| Night repeat rate | 85.72% |

| Worst night CM city | Hyderabad |



\### Experiment Analysis

\- Free delivery increased night orders per assigned user by approximately 14.79%.

\- The increase was statistically significant (p < 0.001).

\- The weekly lift declined over the experiment period, indicating a novelty effect.

\- Free delivery also resulted in more negative contribution margin per user.



\### Technologies Used

\- Python

\- Pandas and NumPy

\- SciPy and Statsmodels

\- Plotly

\- Streamlit

\- Git and GitHub



\### Project Structure

```text

zippto-night-owl/

├── app.py

├── requirements.txt

├── duplicate\_audit.txt

├── src/

│   ├── analyze.py

│   ├── audit\_data.py

│   ├── check\_duplicates.py

│   ├── clean\_data.py

│   ├── inspect\_data.py

│   └── test\_data.py

└── data/

```



\### How to Run



1\. Clone the repository.

2\. Install dependencies:

&#x20;  `pip install -r requirements.txt`

3\. Obtain the authorized project dataset and place it in the expected local data folders.

4\. Run the data-cleaning and analysis scripts.

5\. Run the dashboard:

&#x20;  `streamlit run app.py`



\*\*Note:\*\* Raw and customer-level datasets are intentionally excluded from this public repository.



\### Testing

The project includes automated data validation tests. The latest recorded test run passed 32 tests with zero failures.



\### GitHub Repository

https://github.com/20-01-2004/zippto-night-owl-analytics

