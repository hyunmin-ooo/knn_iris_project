import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. 데이터 로드 (비지도학습이므로 y는 사용하지 않음)
iris = load_iris()
X = iris.data

# 2. 데이터 스케일링
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. K-Means 모델 생성 및 학습
# n_clusters=3 -> 3개 그룹으로 묶겠다
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10) # n_init=10은 안정적인 결과를 위해 추가
clusters = kmeans.fit_predict(X_scaled)

# 4. 결과 시각화 (2D)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap='viridis', marker='o')
# 군집의 중심점 표시
centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.75, marker='X', label='Centroids')

plt.title('K-Means Clustering (K=3)')
plt.xlabel(iris.feature_names[0] + ' (Scaled)')
plt.ylabel(iris.feature_names[1] + ' (Scaled)')
plt.legend()
plt.show()

# (참고) 실제 정답과 비교
# import numpy as np
# print(f"K-Means 군집 결과: {clusters}")
# print(f"실제 붓꽃 품종:    {iris.target}")