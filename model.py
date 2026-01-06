# ================
# IMPORT REQUIRED LIBRARIES
# ===================
# ============
# Pandas ꟷ data handling
# Sklearn ꟷ machine learning tools 

import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_recall_curve,average_precision_score
from sklearn.preprocessing import LabelEncoder

# ================
# LOAD DATASET
# =============
# Load the hospital appointment dataset
df = pd.read_csv(r"C:\Users\Islamiat Seriki\hospital_no_show_project\data\appointments_ml.csv")

# view first rows,column names, and data types
print(df.head())
print(df.columns)
print(df.info())

# ====================
# DATA QUALITY CHECKS
# ====================
# Check missing values per column
print(df.isnull().sum())

# Check duplicated rows
print(df.duplicated().sum())

# =========================
# CHECK CATEGORICAL VALUES
# =======================
# Understand category labels before encoding
print(df["gender"].unique())             
print(df["scheduled_weekday"].unique()) 
print(df["appointment_weekday"].unique()) 

# =========================
# REMOVE DUPLICATE APPOINTMENTS
# ==========================
# Appointment ID should be unique
print(df["appointmentid"].duplicated().sum())

# keep only the first occurences of each appointment
df= df.drop_duplicates(subset="appointmentid",keep="first") 
print(df["appointmentid"].duplicated().sum())

# ===============
# REMOVE INVALID DATES
# ====================
# Keep only rows with valid date relationships
df = df[df["invalid_date_flag"]==False]
print(df["invalid_date_flag"].value_counts())


# =====================
# CONVERT DATE COLUMNS TO DATETIME
# ============================
df["scheduled_date"]=pd.to_datetime(df["scheduled_date"],errors="coerce")
df["appointment_date"]=pd.to_datetime(df["appointment_date"],errors="coerce")
print(df[["scheduled_date","appointment_date"]])

# ----------------
# Encoded Gender (F=0, M=1)
# ----------------
df["gender"]= df["gender"].map({"F":0,"M":1})
print(df["gender"].head(10))

# ------------
# ENCODE WEEKDAYS AS NUMBERS
# ---------------
# Monday=0,.....,Sunday=6
weekdays_mapping ={
    "Monday":0,
    "Tuesday":1,
    "Wednesday":2,
    "Thursday":3,
    "Friday":4,
    "Saturday":5,
    "Sunday":6,
}
df["scheduled_weekday"]=df["scheduled_weekday"].map(weekdays_mapping)
df["appointment_weekday"]=df["appointment_weekday"].map(weekdays_mapping)
print(df[["scheduled_weekday","appointment_weekday"]].head(10))
# Confirm no missing values after endcoding
print(df[["scheduled_weekday","appointment_weekday"]].isna().sum())

# ----------------------
# ENCODE NEIGHBOURHOOD (LABEL ENCODING)
# -----------------------
# Convert text neighbourhoods into numbers
neighbourhood_encoder = LabelEncoder()
df["neighbourhood"]=neighbourhood_encoder.fit_transform(df["neighbourhood"])
print(df["neighbourhood"].head(10))

#---------------------
# Exploratory Data Analysis (EDA)
# -------------------------

# Total number of no-shows
print(df["no_show"].sum())

# Overall appointment breakdown
total_appointments = len(df)
no_shows = df["no_show"].sum()
showed_up = total_appointments - no_shows

print("Total_appointment",total_appointments)
print("No_shows",no_shows)
print("Showed_up",showed_up)

# percentage of no_shows and showed_up
no_show_percentage = (no_shows/total_appointments)*100
showed_up_percentage = (showed_up/total_appointments)*100
print("No_show_percentage",round(no_show_percentage,2), "%")
print("Showed_up_percentage",round(showed_up_percentage,2), "%")

# =======================
# NO-SHOW ANALYSIS BY GENDER
# =========================
total_female = df[df["gender"]==0].shape[0]
total_male =df[df["gender"]==1].shape[0] 

female_no_show = df[df["gender"]==0]["no_show"].sum()
male_no_show = df[df["gender"]==1]["no_show"].sum()

female_no_show_percentage = (female_no_show/total_female) *100
male_no_show_percentage = (male_no_show/total_male) * 100
print("Female_no_show_%",round(female_no_show_percentage,2),"%")
print("Male_no_show_%",round(male_no_show_percentage,2),"%")

# ===================
# NO-SHOW ANALYSIS BY SMS
# ========================
with_sms_appointments = df[df["sms_received"]==1].shape[0]
without_sms_appointments =df[df["sms_received"]==0].shape[0]

# total number of no_show with sms/without sms
no_show_with_sms = df[df["sms_received"]==1]["no_show"].sum()
no_show_without_sms =df[df["sms_received"]==0]["no_show"].sum()

# percentage of no_show with sms and without sms
no_show_with_sms_percentage = (no_show_with_sms/with_sms_appointments)*100
no_show_without_sms_percentage =(no_show_without_sms/without_sms_appointments)*100
print("No_show_with_sms_%",round(no_show_with_sms_percentage,2),"%")
print("No_show_without_sms%",round(no_show_without_sms_percentage,2),"%")

# ==================
# LEAD TIME ANALYSIS
# ==================
# Check the minimum, mean, maximum lead_time_days
print(df["lead_time_days"].min())
print(df["lead_time_days"].mean())
print(df["lead_time_days"].max())
print(df["lead_time_days"].count())
print(df["lead_time_days"].std())

# Define the cut-off points for lead_time bins
bins =(-1,0,7,30,df["lead_time_days"].max())

# Define readable label for each bin
labels =["sameday","short","medium","long"]

df["lead_time_bins"]=pd.cut(
    df["lead_time_days"],
    bins=bins,
    labels=labels
)

# ===================
# AGE GROUP ANALYSIS
# ==================
# check Minimum, Average,Maximum Age
print(df["age"].min())
print(df["age"].mean())
print(df["age"].max())

bins = (-1,12,30,60,df["age"].max())
labels =("infant","young_adult","adult","elderly")
df["age_group"]= pd.cut(
    df["age"],
 bins = bins,
labels= labels
)
print(df["age_group"].value_counts())

# Total number of age_group no_show
infant_no_show = df[df["age_group"]=="infant"]["no_show"].value_counts()
young_adult_no_show = df[df["age_group"]=="young_adult"]["no_show"].value_counts()
adult_no_show = df[df["age_group"]=="adult"]["no_show"].value_counts()
elderly_no_show = df[df["age_group"]=="elderly"]["no_show"].value_counts() 
print("Infant_no_show",infant_no_show)
print("Young_adult_no_show",young_adult_no_show)
print("Adult_no_show",adult_no_show)
print("Elderly_no_show",elderly_no_show)

# ===================
# DROP NON-ML COLUMNS
# =================
# Remove indetifiers
df_clean =df.drop(
    columns=[
    "patientid","appointmentid","scheduled_date","appointment_date",
    "invalid_date_flag","age_group","lead_time_bins","scheduled_day","appointment_day"
],
)
print(df_clean.columns)
# ================================
# DEFINE FEATURES (X)AND TARGET (Y)
# ================================
y =df_clean["no_show"]
x = df_clean.drop(columns =["no_show"])
print(x.shape)
print(y.shape)


# ============================
#  TRAIN-TEST SPLIT
#  ===========================
x_train,x_test, y_train,y_test=train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("X_train_shape:",x_train.shape)
print("X_test_shape:",x_test.shape)
print("Y_train_shape:",y_train.shape)
print("Y_test_shape:",y_test.shape)

# ========================
# BASELINE MODEL - RANDOM FOREST
# ===============================

rf = RandomForestClassifier(random_state=42)
rf.fit(x_train,y_train)
y_pred = rf.predict(x_test)
print(classification_report(y_test,y_pred))

# ======================
# LOGISTIC REGRESSION (CLASS IMBALACE HANDLED)
# ======================================
log_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)
log_model.fit(x_train,y_train)

y_pred = log_model.predict(x_test)
print(classification_report(y_test,y_pred))


# ====================================
# THRESHOLD TURNING (RISK FLAGGING)
# =====================================
y_proba = log_model.predict_proba(x_test)[:,1]
for t in [0.35,0.40,0.45,0.50]:
    y_pred_t = (y_proba >= t).astype(int)
    print(f"\nThreshold:{t}")
    print(classification_report(y_test,y_pred_t))

 # ================================
 # ROC-AUC AND PR-AUC (FINAL MODEL QUALITY)
 # =======================================
roc_auc = roc_auc_score(y_test,y_proba)
print("ROC-AUC:",roc_auc)

precision,recall,thresholds = precision_recall_curve(y_test,y_proba)
pr_auc = average_precision_score(y_test,y_proba)
print("PR-AUC:",pr_auc)










 


















    

















