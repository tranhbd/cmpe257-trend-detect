# Detecting Emerging Topics and Predicting Changes in Search Interest Across U.S. States

This project uses weekly Google Trends data to study when topics begin to trend and predict their search interest across different states over the following weeks. It has 2 stages
- **Stage 1 — Emerging topic detection.** We use a support vector machine (SVM) to classify time windows based on patterns in national search interest.
- **Stage 2 — Geographic forecasting.** For topics identified as emerging, we use historical state-level interest scores to predict each state's score 1, 2, and 4 weeks ahead using Gradient Boosting models.

## Installation

The processed CSV files are included in `data/`. You can use these files and skip the data collection and preprocessing as they might take very long time.

From the project folder, install the dependencies:

```bash
pip install pandas numpy scikit-learn
```
## Data collection

We used Wikipedia categories to identify candidate topics. Then for each topic, we used pytrends to collect three years of weekly Google Trends interest data.

## Data preprocessing

We format the data and remove duplicates. Then apply the Hamed-Rao modified Mann-Kendall test and Sen's slope to determine the emerging events. We check 12-week windows of search interest and moving forward by 4 weeks at a time. For each window, we identify emerging events using 25% growth between the first and last four week averages, a positive Sen's slope, and a Mann-Kendall test with `p < 0.05`.

## Stage 1 - Emerging Topic Detection

We use a Support Vector Machine (SVM) to classify a topic as emerging or non-emerging based on its 12 most recent completed weeks of Google Trends interest scores

The model trains on earlier windows from 80% of the topics. The training fits an SVM with an RBF kernel, C=1, and balanced class weights.

We split the data by topic, keep 20% of the topics for testing (49 topics out of 241 topics) to see how well it detects emerging interest in unseen topics. Of the remaining 192 topics, 153 topics are used for training and 39 topics for validation. We validate with different regularization values C = 0.1, 1, 10, and 100. Then retrain the SVM on all 192 topics.

## Stage 2 - Geographic forecasting

For topics identified as emerging, we forecast future search interest across 15 U.S. states. Each geographic record contains a topic, state, week, and Google Trends interest score.

The model uses the three most recent weekly interest scores for a topic in each state as input features. It predicts the state's interest score:

- 1 week ahead
- 2 weeks ahead
- 4 weeks ahead

The geographic forecasting pipeline:

1. Loads the geographic and emerging-topic datasets.
2. Validates the input data and checks for missing or duplicate records.
3. Merges the geographic scores with the emerging-topic labels.
4. Creates future prediction targets for each forecast horizon.
5. Creates lag features from previous state-level scores.
6. Removes incomplete rows.
7. Splits the data into training, validation, and testing sets.
8. Trains separate Gradient Boosting regression models for each forecast horizon.
9. Evaluates the models using MAE and RMSE.
10. Generates forecasts from the detected emergence events.

## Stage 2 - Geographic Forecasting Results

The Gradient Boosting models were evaluated using mean absolute error (MAE) and root mean squared error (RMSE).

| Forecast horizon | MAE | RMSE |
|---|---:|---:|
| 1 week ahead | 8.72 | 16.54 |
| 2 weeks ahead | 9.60 | 17.49 |
| 4 weeks ahead | 10.69 | 18.79 |

The one-week model produced the lowest error. Forecasting became more difficult as the prediction horizon increased because the model used only recent state-level search-interest scores and did not explicitly model seasonal patterns or sudden changes in interest.

The main functions used in this stage are:

```text
load_geographic_data()
load_emerging_data()
validate_data()
merge_data()
create_prediction_targets()
create_lag_features()
prepare_model_data()
split_model_data()
train_gradient_boosting()
validate_models()
forecast_from_emergence()
test_models()
```
## Live testing (main.py)
The `main.py` script integrates both stages and allows users to test a topic of their choice. This include any topic or query outside the dataset.
Run the following command from the project directory.

```bash
python main.py
```

The program first trains and evaluate both stages using the prepared datasets. Once training is complete, the user is prompted to enter a topic.

1. **Stage 1 — Emergence Detection:** Retrieve 12 weeks of U.S. search interest from Google Trends and display both the statistical labeling result and the SVM prediction. If the SVM classifies the topic as non-emerging, the program stops.
2. **Stage 2 — Geographic Forecasting:** For an emerging topic, retrieve three weeks of search interest for each of the 15 selected states and predict interest 1, 2, and 4 weeks ahead. The program displays the predicted and actual scores for comparison.

The cutoff date is set four weeks before the latest completed week to allow comparison between forecasts and actual observations.

> **Note:** Google Trends may temporarily limit requests (HTTP 429), which can delay or interrupt data collection, especially for stage 2. Queries we used to test out the full system are "Halloween costumes" and "chromosomes".
