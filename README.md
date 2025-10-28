# 머신러닝 알고리즘 비교 과제 (KNN, K-Means, Hierarchical)

## 1. 프로젝트 개요

본 프로젝트는 머신러닝의 주요 알고리즘인 KNN, K-Means, 계층적 군집화의 원리를 이해하고, Python `scikit-learn` 라이브러리를 사용해 실제 데이터(Iris)에 적용해 보는 것을 목표로 합니다.

## 2. 사용된 알고리즘

### 1) KNN (K-Nearest Neighbors)
* **유형:** 지도학습 (Supervised Learning) - 분류 (Classification)
* **설명:** K개의 가장 가까운 이웃의 라벨을 투표하여 분류하는 알고리즘.
* **실행 파일:** `knn_demo.py`

### 2) K-Means
* **유형:** 비지도학습 (Unsupervised Learning) - 군집화 (Clustering)
* **설명:** K개의 중심점(Centroid)을 기준으로 데이터를 K개의 군집으로 나누는 알고리즘.
* **실행 파일:** `kmeans_demo.py`

### 3) 계층적 군집화 (Hierarchical Clustering)
* **유형:** 비지도학습 (Unsupervised Learning) - 군집화 (Clustering)
* **설명:** 모든 데이터를 개별 군집으로 시작하여 가장 가까운 군집끼리 병합해 나가는 알고리즘. 덴드로그램을 통해 군집화 과정을 시각화할 수 있습니다.
* **실행 파일:** `hierarchical_demo.py`

## 3. 실행 방법

1.  필요한 라이브러리를 설치합니다.
    ```bash
    pip install scikit-learn pandas matplotlib scipy
    ```
    (또는 `pip install -r requirements.txt`)

2.  각 Python 파일을 실행합니다.
    ```bash
    python knn_demo.py
    python kmeans_demo.py
    python hierarchical_demo.py
    ```

## 4. 알고리즘 플로우 차트

각 알고리즘의 작동 원리에 대한 플로우 차트는 `presentation.pptx` 파일에 포함되어 있습니다.