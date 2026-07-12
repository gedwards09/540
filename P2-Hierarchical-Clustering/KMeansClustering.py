import numpy as np

from AbstractMetricClustering import AbstractMetricClustering

class KMeansClustering(AbstractMetricClustering):

    def __init__(self, nClusters=None, metric=None):
        super().__init__(nClusters, metric)
        self._nCols = None
        self._clusterCenters = None
        self._clusterAssignments = None

    def Fit(self, X):
        self._nCols = X.shape[1]
        clusterCenters = self._initClusterCenters(X)
        sqdiff = 1
        while sqdiff > 1e-08:
            assignments = self._assignObservations(X, clusterCenters)
            newClusterCenters = self._updateCenters(X, assignments)
            sqdiff = sum([np.sum((newClusterCenters[i] - clusterCenters[i]) ** 2) for i in range(self.NClusters())])
            clusterCenters = newClusterCenters
        self._clusterCenters = clusterCenters
        self._clusterAssignments = assignments

    def _initClusterCenters(self, X):
        nrows = X.shape[0]
        # pick N distinct observations at random
        rowIdxs = np.random.choice(nrows, size=self.NClusters(), replace=False)
        return X[rowIdxs, :]
    
    def _assignObservations(self, X, clusters):
        nrows = X.shape[0]
        nClusters = self.NClusters()
        clusterDistances = np.zeros((nrows, nClusters))
        for row in range(nrows):
            for clusterIdx in range(nClusters):
                clusterDistances[row, clusterIdx] = self.Distance(X[row], clusters[clusterIdx])
        assignments = np.argmin(clusterDistances, axis=1)
        return assignments
    
    def _updateCenters(self, X, assignments):
        nClusters = self.NClusters()
        nCols = self._nCols
        newCenters = np.zeros((nClusters, nCols))
        for clusterIdx in range(nClusters):
           newCenters[clusterIdx] = X[assignments == clusterIdx].mean(axis = 0)
        return newCenters
    
    # public
    def FitPredict(self, X):
        self.Fit(X)
        return self.Predict(X)
    
    # public
    def Predict(self, X):
        return self._assignObservations(X, self._clusterCenters)
    
    # public
    def ClusterCenters(self):
        return self._clusterCenters
    
    # public
    def Score(self, X):
        clusters = self.ClusterCenters()
        assignments = self.Predict(X)
        nrows = X.shape[0]
        sse = 0
        for row in range(nrows):
            clusterIdx = assignments[row]
            sse += np.sum(self.Distance(X[row], clusters[clusterIdx]))
        return sse