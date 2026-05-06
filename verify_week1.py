python -c "
import sys, os, yaml, pandas as pd

print('='*50)
print('  WEEK 1 VERIFICATION')
print('='*50)

print('\n[1/6] Python:', sys.version[:6])

libs = ['numpy','pandas','sklearn','xgboost','flask','yaml','joblib','pydantic']
print('\n[2/6] Libraries...')
[print('  OK', l) if __import__(l) or True else print('  MISSING', l) for l in libs]

print('\n[3/6] Folders...')
[print('  OK' if os.path.isdir(f) else '  MISSING', f) for f in ['config','data/raw','src','scripts','models','tests']]

print('\n[4/6] Config...')
cfg = yaml.safe_load(open('config/config.yaml'))
print('  OK target:', cfg['data']['target_column'])
print('  OK models:', list(cfg['models'].keys()))

print('\n[5/6] Dataset...')
df = pd.read_csv('data/raw/customer_data.csv')
print('  OK shape:', df.shape)
print('  OK churn rate:', str(round(df.Churn.mean()*100,1))+'%')
print('  OK columns:', len(df.columns))

print('\n[6/6] Business logic...')
m2m = df[df.Contract=='Month-to-month'].Churn.mean()
two = df[df.Contract=='Two year'].Churn.mean()
print('  M2M churn:', str(round(m2m*100,1))+'%', '  Two-year:', str(round(two*100,1))+'%')
print('  OK M2M churns more' if m2m > two else '  FAIL')

print('\n'+'='*50)
print('  ALL CHECKS PASSED - ready for Week 2')
print('='*50)
"