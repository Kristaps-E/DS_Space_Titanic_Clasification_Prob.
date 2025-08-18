# DS.v2.5.3.3.5


# Space Titanic: Predicting Alternate Dimension Transport (Kaggle Competition)

#### **Position Statement**

In the year 2912, a spacetime anomaly disrupted the voyage of the Spaceship Titanic. As a Data Scientist, your mission is to predict whether a passenger was transported to an alternate dimension based on their onboard profile and activity logs. This analysis is built upon personal records recovered from the ship's computer system.

#### **Objective:** 

* Observe the dataset and understand what information it contains, as well as identify any valuable information that is missing.

* If necessary, clean the data to retain only valuable information and prevent misleading results.

* Understand how each variable is distributed and how it correlates with other variables.

* Identify and explain variables that could help predicting if the person was transported

* Form hypotheses about the dataset and ML model

* Check which possible ML models would be a best fit for this data set to develop a model which could predict if person was transported with 0.79 accuracy 

* Explore how the best model could be tuned with AutoML

* Apply final model to test.csv and analyze its performance, strengths and weaknesses

* Offer future suggestions, improvements, and possible next steps to increase ML performance and future research

#### **Dataset**

- `train.csv` — contains 2/3 of ~8700 records used for training.  
- `test.csv` — contains 1/3 of ~8700 records used for final prediction.  
- **Target variable:** `Transported` (True/False)

#### **Methodology**

##### **1. Data Cleaning & Preprocessing**
- Missing values handled using logic-based methods and KNN imputation.
- Engineered new features from complex ones (e.g., `Cabin`, `PassengerId`).
- Used log transformation and visual inspection to detect and understand outliers.

##### **2. Hypothesis Testing**
- Used statistical methods (e.g., Chi-Squared test) to test feature relevance.
- Found significant associations (e.g., between `CryoSleep` and `Transported`).

##### **3. Modeling**
- Models used: **XGBoost**, **LightGBM**, **CatBoost**, **Random Forest**, **Logistic Regression**.
- Combined models via **StackingClassifier** and **VotingClassifier** to improve accuracy.
- Used **Optuna** to tune hyperparameters and find optimal configurations.

##### **4. Model Explanation**
- Used **SHAP values** for interpreting feature impact globally and locally.
- Plotted **feature importances** from XGBoost to compare with SHAP.

#### **Results**

| Model                | Accuracy |
|---------------------|----------|
| Base Model (LGBM)   | ~0.79    |
| Tuned XGBoost       | ~0.82    |
| Stacking Ensemble   | ~0.81    |
| Voting Classifier   | ~0.81    |

#### **Key Insights**

- Features like `CryoSleep`, `VIP`, `CabinSide`, and `TotalSpend` had the highest impact.
- SHAP helped reveal the direction and magnitude of influence per feature.
- Ensemble models slightly outperformed single learners


#### **Future Improvements**

* See how model is trained and what results it delivers with different NaN value imputation and with out dropping any rows - Some NaN values could be filled with something like median, as well as 0. Dropped rows could be filled with "missing", "dont have one" and used as separated value for each feature

* For spending's observe: 1. Divide data is two groups - those who spent something and those who did not and drop all other spending features. 2. See how only TotalSpent alone affects models performance 3. For those that had large group spending's divide it all per person and observe how it affects model

* Observe similarities of transported with in the groups of passengers - did they had similar fate? 

* Split age and spenders in different groups like young, middle aged, old etc. and see how it affects corelation and if this is useful. 

* Use other AutoMl tools like Google Cloud AutoML, Tree-based Pipeline Optimization Tool for pipeline, Auto-sklearn with simple data structure

* Combine different ML modules and see how they act together

* Increase amount of iterations for Optuna to find better set of hyperparameters and remove random_state, while doing so, so it can search more randomly to reach results with out repeatability till better parameters are reached. 

* If cryosleep had such impact on passengers transported, maybe there was some connection with electricity - observe other connections to electricity

* Maybe there was a slow fog-like magnetic field moving though, and passengers in cryosleep was affected the most, as they couldn't run from it. Observe possible movement on the deck, ask for spaceships plan

* Maybe if we remove all speedings, it would show more clearer view, as those who spent money has negative corelation with crysleep which is logical as they spent money because they ware awake. 


#### **Submission**

Final predictions were generated using the **tuned XGBoost** model.  
Performance on validation: **~0.823 accuracy**.  
Output saved as: `submission.csv`
