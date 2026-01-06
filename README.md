🏥Hospital Appointment No-Show Prediction-ml

📌 Project Overview

Missed medical appointments (no-shows) cause wasted time, lost revenue, and reduced quality of care in hospitals.

This project uses machine learning to predict patients who are likely to miss their appointments, so hospitals can take preventive actions such as reminders or rescheduling.

The goal is not just high accuracy, but early identification of patients at risk of not showing up.



🎯 Business Objective

> Identify patients who are likely to NOT show up for their appointments and help hospitals reduce no-show rates.




📊 Dataset Summary

Total appointments: 110,512

Patients who showed up: 79.81%

Patients who did not show up: 20.19%


This dataset is imbalanced, which strongly influenced model choice and evaluation strategy.



🧹 Data Cleaning & Preparation

Removed duplicate appointment IDs

Removed invalid dates

Converted date columns to datetime

Encoded categorical variables (gender, weekdays, neighbourhood)

Dropped identifiers and non-ML columns


Final dataset used for modeling:

Rows: 110,512

Features: 13



🔍 Exploratory Data Analysis (EDA) – Key Insights

Gender

Female no-show rate: 20.31%

Male no-show rate: 19.96%

➡ Gender has minimal impact on no-show behavior.


SMS Reminder Effect

No-show with SMS: 27.58%

No-show without SMS: 16.7%

➡ SMS alone does not guarantee attendance.


Age Groups

Adults had the highest number of no-shows

Elderly patients were more reliable

➡ Age influences appointment attendance.


 
 🧠 Machine Learning Models Used

- Random Forest Classifier
   Used as a baseline model to predict patient no-shows.
   Provided moderate accuracy and insight into feature importance.

- Logistic Regression
   Used with class_weight='balanced' to handle the imbalance between showed-up and no-show patients.
   Tested custom thresholds (0.3–0.5) to better capture patients at risk of not showing up.

   Train-test split:

  80% Training / 20% Testing

 Stratified sampling used to preserve class distribution

- Gradient Boosting Classifier
  -Initially tested but *dropped* because it did not provide meaningful improvement for predicting no-shows.



🛠️ Technologies Used

Python

Pandas

Scikit-learn

Logistic Regression

Random Forest

Gradient Boosting Classsifier



📈 Model Evaluation Strategy

Because the goal is to detect no-show patients, we focused on:

Recall (No-show class)

ROC-AUC

PR-AUC

Accuracy alone was not sufficient due to class imbalance.


🧪 Model Results Summary

🔹 Random Forest (Baseline)

Accuracy: 77%

Recall (No-show): 21%

➡ High accuracy but failed to detect most no-shows.



🔹 Logistic Regression (Default Threshold = 0.5)

Accuracy: 67%

Recall (No-show): 56%


➡ Much better at identifying no-show patients.


---

🔹 Threshold Tuning (Key Improvement)

Threshold	Recall (No-show)	Accuracy

0.35	    96%	                       28%
0.40	    85%	                       43%
0.45	    69%	                       59%
0.50	    56%	                       67%


✅ Best trade-off achieved at threshold = 0.45

➡ The model correctly identifies 69 out of 100 no-show patients.


📉 ROC-AUC & PR-AUC

ROC-AUC: 0.66
The model ranks no-show patients higher than show-up patients 66% of the time.

PR-AUC: 0.30
Reasonable performance given the class imbalance.



🏆 Final Model Choice

 Logistic Regression
 Balanced class weights
 Custom threshold = 0.45
 Optimized for no-show detection




💡 Business Recommendations

Hospitals can use this model to:

Flag patients with ≥ 45% predicted no-show probability as high risk

Apply interventions such as:

Reminder phone calls

Multiple SMS reminders

Easy rescheduling options

Controlled overbooking strategies

➡ This can reduce missed appointments and improve efficiency.


🧾 Conclusion

This project demonstrates how machine learning can support healthcare operations by identifying patients at risk of missing appointments. By focusing on recall, probability thresholds, and business impact rather than accuracy alone, hospitals can make better operational decisions.


👤 Author

Islamiat Seriki
Data Analytics & Machine Learning Enthusiast