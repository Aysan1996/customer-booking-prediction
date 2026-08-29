# Predicting Customer Booking Completion

A random forest classifier that predicts whether an airline customer will complete a booking, trained on 50,000 booking records. The goal is not just prediction — it's identifying *which* factors drive booking intent, so acquisition spend and pricing can be aimed at the customers and moments most likely to convert.

## Results

| Metric | Score |
|---|---|
| Accuracy | 0.854 |
| Mean 5-fold CV ROC-AUC | 0.761 |

Accuracy alone is misleading here: the classes are heavily imbalanced (most bookings are not completed), so a model that predicts "no booking" every time already scores ~85%. ROC-AUC is the metric that actually reflects the model's ability to rank customers by booking intent, which is what a targeting use case needs.

### What drives booking intent

Both feature importance and permutation importance (scored on ROC-AUC) point to the same three variables:

1. **`purchase_lead`** — how far in advance the customer books. Partial dependence shows that, on average, a longer lead time *reduces* the probability of completion.
2. **`route`** / **`booking_origin`** — where the customer is flying and booking from. Partial dependence on `booking_origin` is large and strongly non-linear, indicating real structural differences between markets.
3. **`flight_hour`** — time of day, a smaller and smoother effect.

Ancillary choices (extra baggage, preferred seat, in-flight meals) and sales channel contribute only marginal gains.

**Marketing read:** market context dominates booking behaviour. Segmenting by origin market and targeting customers in the short-lead-time window is likely to move conversion far more than optimising channel or ancillary messaging, which behave as secondary tuning levers.

## Dataset

50,000 rows, one per booking enquiry. Target variable is `booking_complete`.

| Column | Meaning |
|---|---|
| `num_passengers` | Number of passengers travelling |
| `sales_channel` | Channel the booking was made on (Internet / Mobile) |
| `trip_type` | Round Trip, One Way, or Circle Trip |
| `purchase_lead` | Days between booking date and travel date |
| `length_of_stay` | Days spent at destination |
| `flight_hour` | Hour of departure |
| `flight_day` | Day of week of departure |
| `route` | Origin–destination pair |
| `booking_origin` | Country the booking was made from |
| `wants_extra_baggage` | Customer requested extra baggage |
| `wants_preferred_seat` | Customer requested a preferred seat |
| `wants_in_flight_meals` | Customer requested in-flight meals |
| `flight_duration` | Flight length in hours |
| `booking_complete` | **Target** — whether the booking was completed |

## Method

1. **EDA** — inspect dtypes and nulls, distributions via histograms, and a correlation heatmap.
2. **Encoding** — ordinal-map the categorical columns (`flight_day`, `sales_channel`, `trip_type`, `route`, `booking_origin`) to numeric codes and cast the feature matrix to float.
3. **Split** — 80/20 train/test, stratified on the target to preserve the class balance.
4. **Model** — `RandomForestClassifier` with default hyperparameters.
5. **Evaluation** — accuracy, confusion matrix, and 5-fold cross-validated ROC-AUC.
6. **Interpretation** — Gini feature importance, permutation importance scored on ROC-AUC, and partial dependence plots for the top drivers.

## Running it

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
jupyter notebook customer_booking_prediction.ipynb
```

The notebook expects the dataset at `data/customer_booking.csv`. That file is not committed to this repo — place your copy there before running.

## Notes and next steps

- `route` and `booking_origin` are label-encoded, which imposes an artificial ordering on nominal categories. Target or frequency encoding would be a more principled treatment and may improve AUC.
- Hyperparameters are left at defaults. `RandomizedSearchCV` over `n_estimators`, `max_depth`, and `min_samples_leaf` is the obvious next lever.
- Given the class imbalance, `class_weight='balanced'` and threshold tuning against precision/recall targets are worth testing before deployment.

## Repository contents

```
customer_booking_prediction.ipynb   Full analysis: EDA → training → evaluation → interpretation
requirements.txt                    Pinned dependencies
.gitignore                          Python / Jupyter ignores
```
