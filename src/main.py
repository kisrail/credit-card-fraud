import pandas as pd
import numpy as np
import matplotlib.pylab as plt
import seaborn as sns
import phik

from sklearn import set_config
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_curve
from xgboost import XGBClassifier

set_config(transform_output='pandas')
SEED = 100

df = pd.read_csv('../data/train.csv')
df = df.drop(columns='id')
test_df = pd.read_csv('../data/test.csv')
row_ids = test_df['id']

def featureEngineering(df):
      risk_flags = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn',
                    'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
      location_mismatch_flags = ['used_vpn', 'is_foreign_transaction', 'ip_country_mismatch', 'billing_shipping_mismatch']

      df_out = df.copy()
      try:
            # (1) AMOUNT INDICATORS
            df_out['amount_to_balance_ratio'] = df_out['amount_usd'] / (df_out['account_balance_usd'] + 1e-5)
            df_out['amount_per_hour'] = df_out['amount_usd'] / (df_out['hours_since_last_txn'] + 1)
            df_out['large_amount_new_card'] = df_out['amount_usd'] / (df_out['card_age_months'] + 1)
            df_out['amount_new_merchant'] = df_out['amount_usd'] * (df_out['is_new_merchant'].astype(int))
            df_out['cvv_retry_amount'] = df_out['cvv_retry_count'] * df_out['amount_usd']
            df_out['is_round_amount'] = (df_out['amount_usd'] % 1 == 0).astype(int)
            df_out['log_amount_usd'] = np.log1p(df_out['amount_usd'])
            df_out['amount_speed'] = np.log1p(df_out['velocity_score']) * np.log1p(df_out['amount_usd'])
      
            # Geographic Indicators
            df_out['distance_per_time'] = df_out['distance_from_home_km'] / (df_out['hours_since_last_txn'] + 1e-5)
            df_out['total_location_mismatch'] = df_out[location_mismatch_flags].astype(int).sum(axis=1)
            df_out['distance_weighted_loc_mismatch'] = df_out['total_location_mismatch'] * df_out['distance_from_home_km']
            df_out['distance_and_foreign'] = df_out['distance_from_home_km'] * (df_out['is_foreign_transaction'].astype(int))
      
            # Time Indicators
            df_out['is_night'] = ((df_out['time_of_day_hour'] > 21) | (df_out['time_of_day_hour'] < 6)).astype(int)
            df_out['is_night_and_online'] = ((df_out['is_night'] == 1) & (df_out['channel'] == 'Online')).astype(int)
            df_out['avg_time_btwn_txns'] = 24.0 / (df_out['txn_count_last_24h'] + 1e-5)
            df_out['recency_vs_avg_velocity'] = df_out['hours_since_last_txn'] / (df_out['avg_time_btwn_txns'] + 1e-5)
            df_out['time_of_day_hour_cos'] = np.cos( (2 * np.pi * df_out['time_of_day_hour']) / 24 )
            df_out['time_of_day_hour_sin'] = np.sin( (2 * np.pi * df_out['time_of_day_hour']) / 24 )
      
            # Risk Indicators
            df_out['risk_weighted_amount'] = df_out['merchant_risk_score'] * df_out['amount_usd']
            df_out['total_risk_flags'] = df_out[risk_flags].astype(int).sum(axis=1)
            df_out['new_merchant_high_risk'] = df_out['is_new_merchant'].astype(int) * df_out['merchant_risk_score']
            df_out['scam_new_merchant'] = ((df_out['is_ai_generated_scam_attempt'] == True) & (df_out['is_new_merchant'] == True)).astype(int)
            df_out['risk_score_mismatch'] = df_out['merchant_risk_score'] * (df_out['ip_country_mismatch'].astype(int))
            df_out['stealth_attempt_score'] = ((df_out['used_vpn'] == True) & (df_out['ip_country_mismatch'] == True)).astype(int)
            df_out['velocity_risk_exposure'] = df_out['velocity_score'] * df_out['merchant_risk_score']
            df_out['retry_velocity_product'] = df_out['cvv_retry_count'] * df_out['velocity_score']
      
            # Behavioral Indicators
            df_out['retry_intensity'] = df_out['cvv_retry_count'] / (df_out['txn_count_last_24h'] + 1)
            df_out['cvv_retry_velocity'] = df_out['cvv_retry_count'] * df_out['velocity_score']
            df_out['anonymous_transaction'] = (df_out['used_vpn'] & df_out['ip_country_mismatch']).astype(int)
            df_out['has_cvv_retry'] = (df_out['cvv_retry_count'] > 0).astype(int)
            df_out['high_cvv_retry'] = (df_out['cvv_retry_count'] > 1).astype(int)
            df_out['cvv_retry_risk'] = df_out['cvv_retry_count'] * df_out['merchant_risk_score']
            df_out['velocity_score_log'] = np.log1p(df_out['velocity_score'])
            

      except KeyError as e:
            print(f'Error: {e}')

      return df_out

X = df.drop(columns='is_fraud')
y = df['is_fraud']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
skf = StratifiedKFold(n_splits=5, random_state=SEED, shuffle=True)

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
      'scam_new_merchant',
      'is_night',
      'is_round_amount',
      'anonymous_transaction',
]

models = {
      'XGBoost': Pipeline([
            ('feature_engineering', FunctionTransformer(featureEngineering, validate=False)),
            ('preprocessor', ColumnTransformer([
                  ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLS)
            ], remainder='passthrough')),
            ('model', XGBClassifier(
                  n_estimators=4000,
                  max_depth=6,
                  learning_rate=0.01,
                  reg_alpha=10,
                  reg_lambda=50,
                  subsample=0.7,
                  colsample_bytree=0.7,
                  min_child_weight=5,
                  eval_metric='logloss',
                  tree_method='hist',
                  scale_pos_weight=(len(y_train) - sum(y_train)) / sum(y_train),
                  random_state=SEED
            ))
      ]),
      'Logistic Regression': Pipeline([
            ('feature_engineering', FunctionTransformer(featureEngineering, validate=False)),
            ('preprocessor', ColumnTransformer([
                  ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLS)
            ], remainder='passthrough')),
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(
                  l1_ratio=0,
                  C=0.01,
                  max_iter=3000,
                  random_state=SEED
            ))
      ])
}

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
      'scam_new_merchant',
      'is_night',
      'is_round_amount',
      'anonymous_transaction',
]

models = {
      'XGBoost': Pipeline([
            ('feature_engineering', FunctionTransformer(featureEngineering, validate=False)),
            ('preprocessor', ColumnTransformer([
                  ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLS)
            ], remainder='passthrough')),
            ('model', XGBClassifier(
                  n_estimators=4000,
                  max_depth=6,
                  learning_rate=0.01,
                  reg_alpha=10,
                  reg_lambda=50,
                  subsample=0.7,
                  colsample_bytree=0.7,
                  min_child_weight=5,
                  eval_metric='logloss',
                  tree_method='hist',
                  scale_pos_weight=(len(y_train) - sum(y_train)) / sum(y_train),
                  random_state=SEED
            ))
      ]),
      'Logistic Regression': Pipeline([
            ('feature_engineering', FunctionTransformer(featureEngineering, validate=False)),
            ('preprocessor', ColumnTransformer([
                  ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLS)
            ], remainder='passthrough')),
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(
                  l1_ratio=0,
                  C=0.01,
                  max_iter=3000,
                  random_state=SEED
            ))
      ])
}

oof_preds = {name: np.zeros(len(X_train)) for name in models}
test_preds = {name: np.zeros(len(X_test)) for name in models}
fold_scores = {name: [] for name in models}

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):

      X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
      y_tr, y_va = y_train.iloc[train_idx], y_train.iloc[val_idx]

      for name, model in models.items():
            print(f"Currently Fitting {name} in Fold {fold + 1}...")

            model.fit(X_tr, y_tr)
            preds_va = model.predict_proba(X_va)[:, 1]
            oof_preds[name][val_idx] = preds_va

            precision, recall, threshold = precision_recall_curve(y_va, preds_va)
            f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-10)

            optimal_idx = np.argmax(f1_scores)
            optimal_threshold = threshold[optimal_idx]

            test_preds[name] += model.predict_proba(X_test)[:, 1] / skf.n_splits
            preds_custom = (preds_va >= optimal_threshold).astype(int)

            score = roc_auc_score(y_va, preds_va)
            fold_scores[name].append(score)

results = {}

for name in models:
      print(f"{name}: {np.mean(fold_scores[name]):.5f} +/- {np.std(fold_scores[name]):.5f}")

best_model = models['XGBoost']
best_model.fit(X_test, y_test)

test_df = test_df.drop(columns='id', errors='ignore')

test_preds = best_model.predict_proba(test_df)[:, 1]

submission_df = pd.DataFrame({
      'id': row_ids,
      'is_fraud': test_preds
})

submission_df.to_csv('../results/submission.csv', index=False)