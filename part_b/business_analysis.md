# Part B: Business Case Analysis

## Scenario Recap

A fashion retailer with 50 stores (urban, semi-urban, rural) runs five different promotions each month and wants to figure out which promotion works best at which store to maximise items sold.

---

## B1. Problem Formulation

### (a) ML Problem Formulation

The target variable here is `items_sold`, i.e., how many items a given store sells in a month under a certain promotion.

Input features I'd consider:

- Store attributes like store_id, store_size, location_type (urban/semi-urban/rural), monthly footfall, customer demographics
- The promotion being run (Flat Discount, BOGO, Free Gift, Category-Specific Offer, Loyalty Points Bonus)
- Time-based features like month, year, whether it's a weekend or festival period
- competition_density, i.e., how many competing stores are nearby

This is a supervised regression problem. We're predicting a continuous number (items sold), not classifying into buckets. The idea is simple: for a given store and month, predict how many items each of the five promotions would sell, then recommend the one with the highest prediction.

### (b) Why items_sold over total revenue?

Revenue depends on too many things the promotion can't control. Product pricing, the mix of expensive vs cheap items, returns, discounts that vary by item. Two stores could run the exact same promotion and show wildly different revenue numbers just because one sells pricier goods. So revenue is a messy signal for judging promotion effectiveness.

Items sold is more directly tied to what the promotion actually does: it gets people to buy stuff. It strips away the pricing noise and gives us a cleaner read on whether a particular promotion drove more purchases.

The general principle is that the target variable should be something the input (here, the promotion) can actually influence in a fairly direct way. If the target is too far removed from what the lever controls, the model ends up learning noise instead of the actual relationship.

### (c) Alternative to a single global model

Running one model across all 50 stores assumes they all respond the same way to promotions. That's not going to hold. A big urban store surrounded by competitors will react differently to a BOGO deal compared to a small rural store where it's the only option in town.

What I'd suggest instead: group stores into clusters based on their characteristics (location type, size, competition level, footfall). You'd probably end up with 4-6 store profiles. Then train a separate model for each cluster. That way, the model for urban high-competition stores isn't being pulled around by data from tiny rural ones.

Training 50 individual per-store models is also an option, but unless you have years of dense data per store, you'll likely overfit. Clustering gives a good balance: the models can specialise without starving for data.

---

## B2. Data and EDA Strategy

### (a) Joining the tables and defining the modelling grain

We have four tables: transactions, store attributes, promotion details, and a calendar (with weekend/festival flags).

The join logic is straightforward:

1. Start from transactions as the base table.
2. Left join store attributes on store_id to get store_size, location_type, competition_density, etc.
3. Left join promotion details on promotion_id or promotion_type to get the promotion that was active.
4. Left join the calendar on transaction_date to pull in is_weekend, is_festival, month, year.

The final modelling table should have one row per store per month per promotion. So Store 12 running Flat Discount in January 2023 would be a single row, with aggregated items_sold as the target.

Before modelling, we'd aggregate the daily transactions up to this monthly grain:

- Sum items_sold per store-month-promotion
- Count the number of transaction days that month
- Calculate the share of weekend vs weekday transactions
- Count festival days in the month

### (b) EDA analyses before modelling

1. Grouped bar chart of average items_sold by promotion type, split by location. This tells us if certain promotions dominate in urban areas but fall flat in rural ones. If that pattern shows up, it supports building separate models or at least adding interaction terms.

2. Histogram and box plot of the target variable (items_sold). Checking for skewness, spread, and extreme values. If it's heavily right-skewed, a log transform might help linear models. Outliers might correspond to festivals or data errors, both worth investigating.

3. Correlation heatmap of numerical features. I'd want to see how competition_density, footfall, and store_size relate to each other and to items_sold. If two features are highly correlated, we might drop one to reduce redundancy, especially for linear models.

4. Time series line plot showing monthly average items_sold, coloured by promotion type. This would reveal seasonal patterns (December spikes, summer dips) and year-over-year trends. If there's clear seasonality, month or quarter should definitely be a feature. A strong upward/downward trend also affects how we split the data for evaluation.

### (c) Handling the 80% no-promotion imbalance

If the vast majority of transactions happened without any promotion running, the model will mostly learn the "no promotion" pattern and won't pick up enough signal about how individual promotions actually perform.

How I'd handle it:

If the goal is just to compare promotions against each other, I'd filter to only the promoted transactions and model just those. The no-promotion data is still useful as a baseline reference, but mixing it into the training set would dilute the promotion-specific learning.

If we also want the model to say "don't run anything this month," then keep "no promotion" as a category but use sample weighting or oversampling on the promoted records so the model pays enough attention to them.

Another thing that helps: building interaction features between promotion_type and store attributes (like promotion x location_type). This gives the model more to work with from the limited promoted data instead of treating each dimension independently.

---

## B3. Model Evaluation and Deployment

### (a) Train-test split and evaluation metrics

Since this is time-ordered data, we should split temporally. Train on the first ~2.5 years and test on the last 6 months or so.

A random split would be wrong here because it'd leak future information into the training set. You'd get inflated metrics that won't hold up in production, since the model will never have access to next month's data when making predictions.

For evaluation, I'd track:

- RMSE: penalises big misses harder than small ones. If we predict 500 items sold and the reality is 200, that's a costly mistake for the store. RMSE reflects that.
- MAE: the average error in items_sold units. Easy for the business team to understand: "we're usually off by about 30 items."
- MAPE: error as a percentage. Useful because a 50-item miss matters much more at a store that sells 100/month than one selling 1000/month.
- R-squared: what fraction of the variation in items_sold the model actually captures. Helps us understand if there's a lot of unexplained noise or if the features are doing a decent job.

### (b) Explaining different recommendations using feature importance

Say the model recommends Loyalty Points for Store 12 in December but Flat Discount for the same store in March.

To figure out why, I'd start with the Random Forest feature importances to see which features matter globally (probably month, is_festival, promotion_type, etc.).

Then I'd use SHAP values to break down the individual predictions. For December: the festival flag is active, and historically Loyalty Points perform well during holidays because shoppers are already spending and the promise of future rewards makes them sticky. For March: no festival, lower footfall, and customers need a more immediate pull like a percentage off.

When explaining this to the marketing team, I'd keep it practical: "In December, people are already coming in. Loyalty Points keep them coming back after the holidays. In March, walk-ins drop, so a direct discount gives people a reason to show up in the first place. The model learned these patterns from the last few years of data."

### (c) End-to-end deployment process

Saving the model: serialise the trained pipeline (preprocessor + model) using joblib and version it (e.g., model_v1_2024.pkl). Store it in cloud storage or a model registry like MLflow.

Monthly prediction workflow: at the start of each month, pull the latest store data and calendar features. For each store, create 5 rows (one per promotion type), run .predict() on all of them, and pick the promotion with the highest predicted items_sold. Output a simple table mapping Store ID to Recommended Promotion and the expected lift.

This can be a scheduled script or an Airflow DAG that runs on the 1st of every month.

For monitoring: track actual vs predicted items_sold after each month ends. Log RMSE and MAE monthly in a dashboard. Also keep an eye on whether the input feature distributions are shifting (new stores, competitor changes) since that can degrade the model silently.

Retraining triggers: if monthly RMSE jumps 15-20% above the original test benchmark, if a new promotion type gets introduced, or if something big changes in the market (new competitor chain, major economic shift). Even without an explicit trigger, retraining quarterly on fresh data is a reasonable default to keep things current. Running periodic A/B tests (model picks for half the stores, human picks for the other half) also helps verify the model is actually useful.
