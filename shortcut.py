import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# load data
df = pd.read_csv('Customer_Segmentation_Test_DS4BC_FHK_Dataset.csv', )

# get an overview of the data
print(df.head())
print(df.info())
print(df.describe())

# think of variables that might be added to or derived from the dataset
# e.g. conducting some research, data enrichment etc.
# take those down and formulate recommendations towards the client
# if you find time and a viable data source, you may of course go ahead and enrich the dataset

# apply at least two customer segmentation approaches to the provided data
# model examples: RFM, k-Means-Algorithm
# summarize the segmentation generated results and derived insights
# compare the model outputs and formulate a recommendation for the customer

# # rfm
# df['recency'] = (df['date'].max() - df['date']).dt.days
# df['frequency'] = df.groupby('customer_id')['customer_id'].transform('count')
# df['monetary_value'] = df.groupby('customer_id')['amount'].transform('sum')

# # k-means
# scaler = StandardScaler()
# X = scaler.fit_transform(df[['recency', 'frequency', 'monetary_value']])
# kmeans = KMeans(n_clusters=3, random_state=0).fit(X)
# labels = kmeans.labels_

# # summarize the segmentation generated results and derived insights
# print(labels.value_counts(normalize=True))
# print(df.groupby(labels)['amount'].sum())

# # compare the model outputs and formulate a recommendation for the customer
# # dbscan
# from sklearn.cluster import DBSCAN
# db = DBSCAN(eps=0.3, min_samples=10).fit(X)
# labels_db = db.labels_

# # gaussian naive bayes
# from sklearn.naive_bayes import GaussianNB
# gnb = GaussianNB().fit(X, labels_km)
# labels_gnb = gnb.predict(X)

# # compare the model outputs and formulate a recommendation for the customer
# print(pd.crosstab(labels, labels_db))
# print(pd.crosstab(labels, labels_km))
# print(pd.crosstab(labels, labels_gnb))
