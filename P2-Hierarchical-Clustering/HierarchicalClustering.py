import numpy as np

from AbstractMetricClustering import AbstractMetricClustering
from UnionFind import UnionFind

class HierarchicalClustering(AbstractMetricClustering):

    s_linkingSingle = 'single'
    s_linkingFull = 'full'

    def __init__(self, nClusters=None, metric=None, linking=s_linkingSingle):
        super().__init__(nClusters=nClusters, metric=metric)
        self._linkingName = linking
        self._nRows = None
        self._distanceMatrix = None
        self._unionFind = None

    # public
    # returns array of cluster assignments [0, 0, 1, 1, 2, ...]
    def FitPredict(self, X):
        self._preFitPredict(X)
        uf = self._unionFind
        while uf.NClusters() > self.NClusters():
            i, j = self._nextMerge()
            uf.Union(i, j)
        clusterIDs = self._assignClusterIDs()
        return self._buildClusterAssignmentArray(clusterIDs)

    def _preFitPredict(self, X):
        nrows = X.shape[0]
        self._nRows = nrows
        self._distanceMatrix = self._initDistanceMatrix(X)
        self._unionFind = UnionFind([i for i in range(nrows)])

    def _initDistanceMatrix(self, X):
        nrows = self._nRows
        distanceMatrix = np.zeros((nrows, nrows))
        for i in range(nrows):
            distanceMatrix[i,i] = 0
            for j in range(i + 1, nrows):
                dist = self.Distance(X[i], X[j])
                distanceMatrix[i, j] = dist
                distanceMatrix[j, i] = dist
        return distanceMatrix
    
    def _nextMerge(self):
        uf = self._unionFind
        minDist = None
        for leftKey in uf.IterateClusters():
            for rightKey in uf.IterateClusters():
                if leftKey >= rightKey:
                    continue
                curDist = self._calcClusterDistance(leftKey, rightKey)
                if minDist == None or curDist < minDist:
                    minDist = curDist
                    mergeCandidate = (leftKey, rightKey)
        return mergeCandidate

    def _nextMergeFromHeap(self):
        heap = self._heap
        uf = self._unionFind
        while heap.Size() > 0:
            data = heap.Remove()
            i, j = data
            if uf.CanUnion(i, j):
                return data
        return None
    
    def _calcClusterDistance(self, left, right):
        uf = self._unionFind
        dist = None
        for leftMember in uf.IterateClusterMembers(left):
            for rightMember in uf.IterateClusterMembers(right):
                curDist = self._distanceMatrix[leftMember, rightMember]
                dist = self._linkingDistance(dist, curDist)
        if dist == None:
            raise Exception(
                "HierarchicalClustering.py:attempted to calculate distance with empty cluster"
            )
        return dist
    
    def _linkingDistance(self, oldLinkingDist, candidateDist):
        if oldLinkingDist == None:
            return candidateDist
        
        if self._linkingName == HierarchicalClustering.s_linkingSingle:
            return HierarchicalClustering._linkingDistanceSingle(
                oldLinkingDist, candidateDist
            )
        elif self._linkingName == HierarchicalClustering.s_linkingFull:
            return HierarchicalClustering._linkingDistanceFull(
                oldLinkingDist, candidateDist
            )
        else:
            # Default
            return HierarchicalClustering._linkingDistanceSingle(
                oldLinkingDist, candidateDist
            )
            
    def _linkingDistanceSingle(oldLinkingDist, candidateDist):
        if candidateDist < oldLinkingDist:
            return candidateDist
        else:
            return oldLinkingDist
        
    def _linkingDistanceFull(oldLinkingDist, candidateDist):
        if candidateDist > oldLinkingDist:
            return candidateDist
        else:
            return oldLinkingDist
        
    def _assignClusterIDs(self):
        uf = self._unionFind
        id = 0
        dic = {}
        for key in uf.IterateClusters():
            dic[key] = id
            id += 1
        return dic
    
    def _buildClusterAssignmentArray(self, clusterIDs):
        nrows = self._nRows
        uf = self._unionFind
        return [clusterIDs[uf.Find(i)] for i in range(nrows)]
