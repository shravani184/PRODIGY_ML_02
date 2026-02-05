import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

df=pd.read_csv("Mall_Customers.csv")

x=df[["Annual Income (k$)","Spending Score (1-100)"]]

scaler=StandardScaler()
x_scaled=scaler.fit_transform(x)

wcss=[]

for k in range(1,11):
    kmeans=KMeans(n_clusters=k,random_state=42)
    kmeans.fit(x_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1,11),wcss)
plt.xlabel("Number of clusters")
plt.ylabel("WCSS")
plt.title("ELbow Method")
plt.show()

kmeans=KMeans(n_clusters=5,random_state=42)
clusters=kmeans.fit_predict(x_scaled)

df["Cluster"]=clusters

plt.scatter(
    x["Annual Income (k$)"], 
    x["Spending Score (1-100)"], 
    c=df["Cluster"], 
    cmap="viridis"
)
plt.xlabel("Annual Income(k$)")
plt.ylabel("Spending Score(1-100)")
plt.title("Customer Segmentation")

plt.show()

