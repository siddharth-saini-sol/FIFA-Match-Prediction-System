import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from sklearn.metrics import auc
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('C:/Users/siddh/OneDrive/Desktop/python ai ml/program/project/fifa prediction model/results.csv')
#print(df.head(7))
#print(df.info())
df['date'] = pd.to_datetime(df['date'], format='mixed')

df.info()
df = df[df['date'].dt.year>=1990]


df = df.dropna()

print(df.head())

#pd.unique(df['home_team'])
print("--------------unique---------------------")
print(pd.unique(df['tournament']))

important = [
    'FIFA World Cup',
    'FIFA World Cup qualification',
    'FIFA Series',
    'UEFA Euro',
    'UEFA Euro qualification',
    'Gold Cup',
    'AFC Asian Cup',
    'Gold Cup qualification',
    'AFC Asian Cup qualification'
]

df = df[df['tournament'].isin(important)]



len(pd.unique(df['home_team']))

df = df.drop(['tournament','city','country'], axis=1)

def result(row):
    if row['home_score'] > row['away_score']:
        return 'Home Win'
    elif row['home_score'] < row['away_score']:
        return 'Away Win'
    else:
        return 'Draw'

df['result'] = df.apply(result, axis=1)

print(df.head())
lst = [
    "Argentina",
    "Australia",
    "Austria",
    "Belgium",
    "Bosnia and Herzegovina",
    "Brazil",
    "Canada",
    "Colombia",
    "Croatia",
    "Curaçao",
    "Czechia",
    "DR Congo",
    "Ecuador",
    "Egypt",
    "England",
    "France",
    "Germany",
    "Ghana",
    "Haiti",
    "Iran",
    "Iraq",
    "Ivory Coast",
    "Japan",
    "Jordan",
    "Mexico",
    "Morocco",
    "Netherlands",
    "New Zealand",
    "Norway",
    "Panama",
    "Paraguay",
    "Portugal",
    "Qatar",
    "Saudi Arabia",
    "Scotland",
    "Senegal",
    "South Africa",
    "South Korea",
    "Spain",
    "Sweden",
    "Switzerland",
    "Tunisia",
    "Türkiye",
    "United States",
    "Uruguay",
    "Uzbekistan",
    "Algeria",
    "Cape Verde"
]
df = df[df['home_team'].isin(lst)& df['away_team'].isin(lst)]
print(df)
print(df.shape)
print(df['home_team'].nunique)
df =df.reset_index()
print(df)
df = df.sort_values('date')
print(df)
data_home = {'Home Win':1,'Draw':0.5,'Away Win':0}
data_away = {'Home Win':0,'Draw':0.5,'Away Win':1}
df['Home_Win'] = df['result'].map(data_home)
df['Away_Win'] = df['result'].map(data_away)  #------------------------------------------------
print(df)
dict = {}
rating = 1500
team = df['home_team']
for i in df['home_team']:
    if i not in dict:
        dict[i] = rating
print(dict)
df['elo_home'] = df['home_team'].map(dict)
df['elo_away'] = df['away_team'].map(dict)
print(df.info())
print(df)
home_elo_r = df.loc[:,['elo_home']]
away_elo_r = df.loc[:,['elo_away']]
"""
k = 20
for i in range(len(df)):
    home_elo_r = df.loc[i,'elo_home']
    away_elo_r = df.loc[i,'elo_away']
    s_home = df.loc[i,'Home_Win']
    s_away = df.loc[i,'Away_Win']
    e_home = 1/(1+10**((away_elo_r-home_elo_r)/400))
    e_away = 1-e_home
    new_rate_home = home_elo_r+k*(s_home-e_home)
    new_rate_away = away_elo_r+k*(s_away-e_away)
    #print("--.",new_rate_away,"---",new_rate_home)
    df.loc[i,'home_rate'] = new_rate_home
    df.loc[i,'away_rate'] = new_rate_away
print(df)"""
home_elo_list = []
away_elo_list = []
elo = {}
K = 20
START_RATING = 1500

for i in range(len(df)):

    home = df.loc[i,'home_team']
    away = df.loc[i,'away_team']

    if home not in elo:
        elo[home] = START_RATING

    if away not in elo:
        elo[away] = START_RATING

    home_rating = elo[home]
    away_rating = elo[away]

    # store ratings BEFORE match
    home_elo_list.append(home_rating)
    away_elo_list.append(away_rating)

    s_home = df.loc[i,'Home_Win']
    s_away = df.loc[i,'Away_Win']

    e_home = 1/(1+10**((away_rating-home_rating)/400))
    e_away = 1-e_home

    new_home = home_rating + K*(s_home-e_home)
    new_away = away_rating + K*(s_away-e_away)

    # update dictionary
    elo[home] = new_home
    elo[away] = new_away
#print(elo)
#print(home_elo_list)
df['home_elo'] = home_elo_list
df['away_elo'] = away_elo_list
#print(home_elo_r)
print(df)
df =  df.drop(['date','index'],axis=1)
print(df.tail(10))
df['home_team'] = (df['home_team'].astype(str).str.replace(" ","_"))
df['away_team'] = (df['away_team'].astype(str).str.replace(" ","_"))
df.columns = (df.columns.str.replace(" ","_").str.strip().str.lower())
print(df.duplicated().sum())
print(df.isnull().sum())
df['elo_diff'] = df['home_elo'] - df['away_elo']
#print(df.head(10))
#print(df.tail(10))
#encoder = LabelEncoder()
#data = pd.concat([df['home_team'],df['away_team']]).unique()
#encoeded = encoder.fit_transform(data)
#dic = {}
#for key,val in zip(data,encoeded):
#    dic[key] = val
#print(dic)
#df['home_team'] = df['home_team'].map(dic)
#df['away_team'] = df['away_team'].map(dic)
print(df.head(10))
print(df.tail(10))


#col = df[['result']]
#encoded = encoder.fit_transform(col)
#encoded_df = pd.DataFrame(encoded , columns=encoder.get_feature_names_out())
#df = pd.concat([df.drop(columns=['result']),encoded_df],axis=1)
#print(df)
data = {'Home Win':2,'Draw':1,'Away Win':0}
df['result']= df['result'].map(data)
print(df.head(10))
print(df.tail(10))
x = df[['home_elo','away_elo','elo_diff']]
y = df['result']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.35,random_state=42)
lg = LogisticRegression()
lg.fit(x_train,y_train)
y_pred_lg = lg.predict(x_test)
print("acc of lg",accuracy_score(y_test,y_pred_lg))
rf = RandomForestClassifier()
rf.fit(x_train,y_train)
y_pred_rf = rf.predict(x_test)
print("acc of rf",accuracy_score(y_test,y_pred_rf))

xgb = XGBClassifier(
    objective='multi:softmax',
    num_class=3,

    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,

    subsample=0.8,
    colsample_bytree=0.8,

    min_child_weight=3,
    gamma=0.1,

    random_state=42
)
xgb.fit(x_train, y_train)

y_pred_xgb = xgb.predict(x_test)
print("acc of xgb",accuracy_score(y_test,y_pred_xgb))

print(lg.predict([[1385.68,1462.15,-78.46]]))
print(rf.predict([[1385.68,1462.15,-78.46]]))
print(xgb.predict([[1385.68,1462.15,-78.46]]))

print(lg.predict([[1452.97,1434.94,18]]))
print(rf.predict([[1452.97,1434.94,18]]))
print(xgb.predict([[1452.97,1434.94,18]]))


print(lg.predict([[1577,1467,110]]))
print(rf.predict([[1577,1467,110]]))
print(xgb.predict([[1577,1467,110]]))


print((df.groupby('result')[['elo_diff','home_elo','away_elo']]).mean())
print((df[['elo_diff','home_elo','away_elo']].corr(numeric_only=True)))
data_in = df.set_index(['home_team','away_team'])
dfdata = pd.concat([df['home_team'],df['away_team']])
x = (dfdata.value_counts())
print(df.columns)
dic = {}
dic_loss = {}
data = pd.concat([df['home_team'],df['away_team']]).unique()    
for i in data:
       
    dfdata1= df[df['home_team']==i]['home_win'].sum()
    dfdata2 = df[df['away_team']==i]['away_win'].sum()
    wins = dfdata1+dfdata2
    #print(wins)
    totalmatch = df[df['home_team']==i]['result'].count()
    totalmatch2 = df[df['away_team']==i]['result'].count()
    total = totalmatch+totalmatch2
    #print(total)
    winRate = (wins/total)*100
    #print(winRate)
    dic[i] = winRate
    dfdata1= df[df['home_team']==i]['away_win'].sum()
    dfdata2 = df[df['away_team']==i]['home_win'].sum()
    loss = dfdata1+dfdata2
    #print(wins)
    totalmatch = df[df['home_team']==i]['result'].count()
    totalmatch2 = df[df['away_team']==i]['result'].count()
    total = totalmatch+totalmatch2
    #print(total)
    lossRate = (loss/total)*100
    #print(winRate)
    dic_loss[i] = lossRate

print(dic)
print(dic_loss)
df['winRate_home'] = df['home_team'].map(dic)
df['winRate_away'] = df['away_team'].map(dic)
df['lossRate_home'] = df['home_team'].map(dic_loss)
df['lossRate_away'] = df['away_team'].map(dic_loss)
print(df.head(5))
print(df.tail(10))


x = df[['winRate_home','winRate_away','lossRate_home','lossRate_away','home_elo','away_elo','elo_diff']]
y = df['result']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.35,random_state=42)
lg = LogisticRegression()
lg.fit(x_train,y_train)
y_pred_lg = lg.predict(x_test)
print("acc of lg",accuracy_score(y_test,y_pred_lg))
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42
)
rf.fit(x_train,y_train)
y_pred_rf = rf.predict(x_test)
print("acc of rf",accuracy_score(y_test,y_pred_rf))

xgb = XGBClassifier(
    objective='multi:softmax',
    num_class=3,

    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,

    subsample=0.8,
    colsample_bytree=0.8,

    min_child_weight=3,
    gamma=0.1,

    random_state=42
)
xgb.fit(x_train, y_train)

y_pred_xgb = xgb.predict(x_test)
print("acc of xgb",accuracy_score(y_test,y_pred_xgb))
#1574.68,1512.84,61.84,41.04,47.47
# 60.000000,43.406593,40.00000056.593407,1458.441292,1424.846929,33.594363  US
print("result-----------0:away 2:usa----------------------------------------------")
print(lg.predict([[60.000000,43.406593,40.00000056,593407,1458.441292,1424.846929,33.594363 ]]))
print(rf.predict([[60.000000,43.406593,40.00000056,593407,1458.441292,1424.846929,33.594363 ]]))
print(xgb.predict([[60.000000,43.406593,40.00000056,593407,1458.441292,1424.846929,33.594363]]))
"""
print(lg.predict([[41.044776   ,  47.474747      ,58.955224      ,52.525253,1577.662863  ,1447.136989,  130.525875]]))
print(rf.predict([[41.044776   ,  47.474747      ,58.955224      ,52.525253,1577.662863  ,1447.136989,  130.525875]]))
print(xgb.predict([[41.044776   ,  47.474747      ,58.955224      ,52.525253,1577.662863  ,1447.136989,  130.525875]]))
"""
print("propability--------------------------------------------------------")
print(lg.predict_proba([[ 60.000000,43.406593,40.00000056,593407,1458.441292,1424.846929,33.594363]]))
print(rf.predict_proba([[ 60.000000,43.406593,40.00000056,593407,1458.441292,1424.846929,33.594363]]))
print(xgb.predict_proba([[ 60.000000,43.406593,40.00000056,593407,1458.441292,1424.846929,33.594363]]))

print(confusion_matrix(y_test,y_pred_lg))
print(confusion_matrix(y_test,y_pred_rf))
print(confusion_matrix(y_test,y_pred_xgb))
print(classification_report(y_test,y_pred_lg))
print(classification_report(y_test,y_pred_rf))
print(classification_report(y_test,y_pred_xgb))

import seaborn as sns

cm = confusion_matrix(y_test,y_pred_lg)
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues_r',xticklabels=['loss','draw','win'],yticklabels=['loss','draw','win'])
plt.title("logistic")
#plt.show()
cm = confusion_matrix(y_test,y_pred_rf)
sns.heatmap(cm,annot=True,fmt='d',cmap='Purples',xticklabels=['loss','draw','win'],yticklabels=['loss','draw','win'])
plt.title("random forest")
#plt.show()
cm = confusion_matrix(y_test,y_pred_xgb)
sns.heatmap(cm,annot=True,fmt='d',cmap='Purples',xticklabels=['loss','draw','win'],yticklabels=['loss','draw','win'])
plt.title("boost")
#plt.show()

print(df.tail(10))

dic_winrate= {}
dic_lossrate = {}
home_elo_dic = {}
away_elo_dic = {}
data = pd.concat([df['home_team'],df['away_team']]).unique()    
print(data)
for i in data:
    dic_win = df[df['home_team']==i]['winRate_home'].iloc[-1]
    dic_loss = df[df['home_team']==i]['lossRate_home'].iloc[-1]
    home_edic = df[df['home_team']==i]['home_elo'].iloc[-1]
    away_edic = df[df['away_team']==i]['away_elo'].iloc[-1]
    dic_winrate[i] = dic_win
    dic_lossrate[i] = dic_loss
   # print(i,"-->home",home_edic,"-->awa",away_edic)
    home_elo_dic[i] = home_edic
    away_elo_dic[i] = away_edic
print(dic_winrate)
print("-----------------------")
print(dic_lossrate)
print("-----------------------")
print(home_elo_dic)
print("-----------------------")
print(away_elo_dic)
print("-----------------------")

def predict_match(home_team, away_team):

    home_team = home_team.strip().replace(" ", "_").title()
    away_team = away_team.strip().replace(" ", "_").title()

    if home_team not in dic_winrate:
        raise Exception(f"{home_team} not found")

    if away_team not in dic_winrate:
        raise Exception(f"{away_team} not found")

    value_winrate_home = dic_winrate[home_team]
    value_winrate_away = dic_winrate[away_team]

    value_lossrate_home = dic_lossrate[home_team]
    value_lossrate_away = dic_lossrate[away_team]

    value_elo_home = home_elo_dic[home_team]
    value_elo_away = away_elo_dic[away_team]

    elo_diff = value_elo_home - value_elo_away

    values = [[
        value_winrate_home,
        value_winrate_away,
        value_lossrate_home,
        value_lossrate_away,
        value_elo_home,
        value_elo_away,
        elo_diff
    ]]

    rf_prob = rf.predict_proba(values)[0]
    rf_pred = rf.predict(values)[0]
    if rf_pred == 0:
        rf_pred = away_team
    elif rf_pred == 1:
        rf_pred = "draw"
    else:
        rf_pred = home_team
    
    xgb_prob = xgb.predict_proba(values)[0]
    xgb_pred = xgb.predict(values)[0]
    if xgb_pred == 0:
        xgb_pred = away_team
    elif xgb_pred == 1:
        xgb_pred = "Draw"
    else:
        xgb_pred = home_team

    label = {
        0: "Away Win",
        1: "Draw",
        2: "Home Win"
    }

    return {

        "random_forest":{

            "prediction":rf_pred,

            "probability":rf_prob.tolist()

        },

        "xgboost":{

            "prediction":xgb_pred,

            "probability":xgb_prob.tolist()

        }

    }
"""
value_input_home = input('enter').strip().replace(" ","_").title()
value_input_away = input('enter').strip().replace(" ","_").title()

if value_input_home in dic_winrate:
    value_winrate_home = dic_winrate[value_input_home]
    

if value_input_home in dic_lossrate:
    value_lossrate_home = dic_lossrate[value_input_home]
    

if value_input_away in dic_winrate:
    value_winrate_away = dic_winrate[value_input_away]
    

if value_input_away in dic_lossrate:
    value_lossrate_away = dic_lossrate[value_input_away]
    

if value_input_home in home_elo_dic:
    value_elo_home = home_elo_dic[value_input_home]
    

if value_input_away in away_elo_dic:
    value_elo_away = away_elo_dic[value_input_away]
    
elo_diff = value_elo_home - value_elo_away

values = [[value_winrate_home,value_winrate_away,value_lossrate_home,value_lossrate_away,value_elo_home,value_elo_away,elo_diff]]
print(values)


print(rf.predict_proba(values))
print(xgb.predict_proba(values))
"""
ALL_TEAMS = sorted(list(dic_winrate.keys()))
def get_all_teams():

    return ALL_TEAMS

print(get_all_teams())
print(predict_match("England", "Brazil"))