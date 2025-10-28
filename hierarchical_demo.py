import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
import scipy.cluster.hierarchy as sch # 덴드로그램을 위한 라이브러리

# 1. 데이터 로드
iris = load_iris()
X = iris.data

# 2. 데이터 스케일링
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 덴드로그램(Dendrogram) 그리기 (최적의 K를 찾기 위함) ---
plt.figure(figsize=(10, 7))
# linkage: 군집 간 거리 계산 방법. 'ward'는 분산을 최소화하는 방향으로 합침
dendrogram = sch.dendrogram(sch.linkage(X_scaled, method='ward'))
plt.title('Dendrogram (Hierarchical Clustering)')
plt.xlabel('Data Points (Index)')
plt.ylabel('Euclidean Distances')
plt.axhline(y=10, color='r', linestyle='--') # 예: 이 선을 기준으로 자르면 3개 군집
plt.show()

# --- 3. 덴드로그램을 바탕으로 모델 생성 (예: 3개 군집) ---
# n_clusters=3 -> 덴드로그램을 보고 3개로 결정
hierarchical = AgglomerativeClustering(n_clusters=3, metric='euclidean', linkage='ward')
clusters = hierarchical.fit_predict(X_scaled)

# 4. 결과 시각화 (2D)
plt.figure(figsize=(10, 7))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap='viridis', marker='o')
plt.title('Hierarchical Clustering (K=3)')
plt.xlabel(iris.feature_names[0] + ' (Scaled)')
plt.ylabel(iris.feature_names[1] + ' (Scaled)')
plt.show()