import pandas as pd
import numpy as np
import matplotlib.pylab as plt
import seaborn as sns
import phik

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 100

df = pd.read_csv('./data/train.csv')

def featureEngineering(df):
      risk_flags = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn',
                    'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
      location_mismatch_flags = ['used_vpn', 'is_foreign_transaction', 'ip_country_mismatch', 'billing_shipping_mismatch']
      df_out = df.copy()

      # Amount Indicators
      df_out['amount_to_balance_ratio'] = df_out['amount_usd'] / (df_out['account_balance_usd'] + 1e-5)
      df_out['amount_per_hour'] = df_out['amount_usd'] / (df_out['hours_since_last_txn'] + 1)
      df_out['large_amount_new_card'] = df_out['card_age_months'] * df_out['amount_usd']
      df_out['amount_new_merchant'] = df_out['amount_usd'] * (df_out['is_new_merchant'].astype(int))

      # Geographic Indicators
      df_out['distance_per_time'] = df_out['distance_from_home_km'] / (df_out['hours_since_last_txn'] + 1e-5)
      df_out['total_location_mismatch'] = df_out[location_mismatch_flags].astype(int).sum(axis=1)
      df_out['distance_weighted_loc_mismatch'] = df_out['total_location_mismatch'] * df_out['distance_from_home_km']
      df_out['distance_and_foreign'] = df_out['distance_from_home_km'] * (df_out['is_foreign_transaction'].astype(int))

      # Time Indicators
      df_out['is_night'] = ((df_out['time_of_day_hour'] > 21) | (df_out['time_of_day_hour'] < 6)).astype(int)
      df_out['is_night_and_online'] = ((df_out['is_night'] == 1) & (df_out['channel'] == 'Online')).astype(int)
      df_out['last_transactions'] = df_out['txn_count_last_24h'] * df_out['hours_since_last_txn']

      # Risk Indicators
      df_out['risk_weighted_amount'] = df_out['merchant_risk_score'] * df_out['amount_usd']
      df_out['total_risk_flags'] = df_out[risk_flags].astype(int).sum(axis=1)
      df_out['new_merchant_high_risk'] = df_out['is_new_merchant'].astype(int) * df_out['merchant_risk_score']
      df_out['scam_new_merchant'] = ((df_out['is_ai_generated_scam_attempt']) & (df_out['is_new_merchant'] == True)).astype(int)
      df_out['risk_score_mismatch'] = df_out['merchant_risk_score'] * (df_out['ip_country_mismatch'].astype(int))

      # Behavioral Indicators
      df_out['retry_intensity'] = df_out['cvv_retry_count'] / (df_out['txn_count_last_24h'] + 1)
      df_out['cvv_retry_velocity'] = df_out['cvv_retry_count'] * df_out['velocity_score']
      df_out['anonymous_transaction'] = (df_out['used_vpn'] & df_out['ip_country_mismatch']).astype(int)

      # Log-transform
      df_out['amount_speed'] = np.log1p(df_out['velocity_score']) * np.log1p(df_out['amount_usd'])
      df_out['velocity_score'] = np.log1p(df_out['velocity_score'])
      df_out['amount_usd'] = np.log1p(df_out['amount_usd'])

      return df_out

X = df.drop(columns='is_fraud')
y = df['is_fraud']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=SEED)

NUMERICAL_COLS = [
      'amount_usd',
      'hours_since_last_txn',
      'txn_count_last_24h',
      'distance_from_home_km',
      'card_age_months',
      'customer_age',
      'account_balance_usd',
      'cvv_retry_count',
      'velocity_score',
      'time_of_day_hour',
      'merchant_risk_score',
      'prior_disputes',

      # Engineered Features
      'amount_to_balance_ratio',
      'amount_per_hour',
      'large_amount_new_card',
      'amount_speed',
      'amount_new_merchant',
      'distance_per_time',
      'total_location_mismatch',
      'distance_weighted_loc_mismatch',
      'distance_and_foreign',
      'last_transactions',
      'risk_weighted_amount',
      'total_risk_flags',
      'new_merchant_high_risk',
      'risk_score_mismatch',
      'retry_intensity',
      'cvv_retry_velocity',
      'anonymous_transaction'
]

CATEGORICAL_COLS = [
      'merchant_category',
      'card_type',
      'auth_method',
      'channel',
      'device_type',
      'is_foreign_transaction',
      'is_new_merchant',
      'used_vpn',
      'ip_country_mismatch',
      'billing_shipping_mismatch',
      'is_ai_generated_scam_attempt',
      'day_of_week',
      'is_night_and_online',
      'scam_new_merchant'
]

models_pipeline = {
      'Logistic Regression': Pipeline([
            ('feature_engineering', FunctionTransformer(featureEngineering, validate=False)),
            ('preprocessor', ColumnTransformer([
                  ('scaler', StandardScaler(), NUMERICAL_COLS),
                  ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLS),
            ], remainder='passthrough')),
            ('model', LogisticRegression(
                  l1_ratio=0,
                  C=0.8,
                  max_iter=200,
                  solver='lbfgs',
                  class_weight='balanced',
                  random_state=SEED
            ))
      ]),
      'Random Forest': Pipeline([
            ('feature_engineering', FunctionTransformer(featureEngineering, validate=False)),
            ('preprocessor', ColumnTransformer([
                  ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLS)
            ], remainder='passthrough')),
            ('model', RandomForestClassifier(
                  n_estimators=200,
                  max_depth=8,
                  max_features='sqrt',
                  class_weight='balanced',
                  random_state=SEED
            ))
      ]),
      'XGBoost': Pipeline([
            ('feature_engineering', FunctionTransformer(featureEngineering, validate=False)),
            ('preprocessor', ColumnTransformer([
                  ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLS)
            ], remainder='passthrough')),
            ('model', XGBClassifier(
                  n_estimators=300,
                  max_depth=8,
                  learning_rate=0.03,
                  subsample=0.8,
                  colsample_bytree=0.8,
                  min_child_weight=8,
                  eval_metric='auc',
                  tree_method='hist',
                  scale_pos_weight=(len(y_train) - sum(y_train)) / sum(y_train),
                  random_state=SEED
            ))
      ]),
      'LightGBM': Pipeline([
            ('feature_engineering', FunctionTransformer(featureEngineering, validate=False)),
            ('preprocessor', ColumnTransformer([
                  ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLS)
            ], remainder='passthrough')),
            ('model', LGBMClassifier(
                  n_estimators=1000,
                  learning_rate=0.01,
                  max_depth=8,
                  class_weight='balanced',
                  random_state=SEED
            ))
      ])
}

skf = StratifiedKFold(n_splits=3, random_state=SEED, shuffle=True)
results = {}

for name, model in models_pipeline.items():
      cv_scores = cross_val_score(
            estimator=model,
            X=X_train,
            y=y_train,
            cv=skf,
            scoring='roc_auc'
      )
      results[name] = {
            'fold_scores': cv_scores,
            'mean_auc': np.round(cv_scores.mean(), 4),
            'std_auc': np.round(cv_scores.std(), 4)
      }

results_df = pd.DataFrame([
      {
            'Model': model_name,
            'Mean ROC-AUC': f"{metrics['mean_auc']}",
            'Std ROC-AUC': f"{metrics['std_auc']}",
            'Score': f"{metrics['mean_auc']} ± {metrics['std_auc']}"
      }
      for model_name, metrics in results.items()
      if isinstance(metrics, dict)
])
best_model = models_pipeline[results_df.loc[results_df['Mean ROC-AUC'].idxmax(), 'Model']]
best_model.fit(X_train, y_train)

test_df = pd.read_csv('./data/test.csv')
row_ids = test_df['id']
test_df = test_df.drop(columns='id', errors='ignore')

test_probs = best_model.predict_proba(test_df)[:, 1]

submission_df = pd.DataFrame({
      'id': row_ids,
      'is_fraud': np.round(test_probs, 4)
})

submission_df.to_csv('./results/submission.csv', index=False)