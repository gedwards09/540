import numpy as np

class AbstractMetricClustering:

    s_metricEuclidean = 'Euclidean'
    s_metricManhattan = 'Manhattan'
    s_nClustersDefault = 5

    def __init__(self, nClusters=s_nClustersDefault, metric=s_metricEuclidean):
        self._nClusters = nClusters if nClusters != None else AbstractMetricClustering.s_nClustersDefault
        self._metricName = metric if metric != None else AbstractMetricClustering.s_metricEuclidean
        self._fpDistance = self.__initDistanceFunc()

    def __initDistanceFunc(self):
        if self._metricName == AbstractMetricClustering.s_metricEuclidean:
            return AbstractMetricClustering.__euclideanDistanceFunc
        elif self._metricName == AbstractMetricClustering.s_metricManhattan:
            return AbstractMetricClustering.__manhattanDistanceFunc
        else:
            # Defualt
            return AbstractMetricClustering.__euclideanDistanceFunc
        
    def __euclideanDistanceFunc(x, y):
        # Note NaN distances defaults to 0
        return np.sqrt(np.sum((x - y) ** 2))
        
    def __manhattanDistanceFunc(x, y):
        return np.sum(np.abs(x - y))
    
    # public
    def Distance(self, a, b):
        return self._fpDistance(a, b)
    
    # public
    def NClusters(self):
        return self._nClusters