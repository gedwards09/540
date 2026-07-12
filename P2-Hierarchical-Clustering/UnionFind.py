class UnionFind:
    
    def __init__(self, array):
        self._array = array
        self._ix = UnionFind._initIx(array)
        self._parent = UnionFind._initParentArray(array)
        self._nClusters = UnionFind._initNClusters(array)
        self._clusterMembers = UnionFind._initClusterMembers(array)
    
    def _initIx(array):
        return {array[idx]:idx for idx in range(len(array))}

    def _initParentArray(array):
        # each element is initialized as its own parent
        return [idx for idx in range(len(array))]
    
    def _initNClusters(array):
        return len(array)
    
    def _initClusterMembers(array):
        return {i:[i] for i in range(len(array))}
    
    def Union(self, left, right):
        leftIdx = self._ix[left]
        rightIdx = self._ix[right]
        leftRootIdx = self._findRootIdx(leftIdx)
        rightRootIdx = self._findRootIdx(rightIdx)
        if leftRootIdx == rightIdx:
            return
        
        self._parent[rightRootIdx] = leftRootIdx
        self._clusterMembers[leftRootIdx] = self._clusterMembers[leftRootIdx]\
                + self._clusterMembers[rightRootIdx]
        del self._clusterMembers[rightRootIdx]
        self._nClusters -= 1

    def Find(self, element):
        elementIdx = self._ix[element]
        rootIdx = self._findRootIdx(elementIdx)
        return self._array[rootIdx]
    
    def _findRootIdx(self, elementIdx):
        currentIdx = elementIdx
        parentIdx = self._parent[currentIdx]
        while parentIdx != currentIdx:
            nextIdx = self._parent[parentIdx]
            if nextIdx != parentIdx:
                self._parent[currentIdx] = nextIdx
            currentIdx = nextIdx
            parentIdx = self._parent[currentIdx]
        if currentIdx != self._parent[elementIdx]:
            self._parent[elementIdx] = currentIdx
        return currentIdx
    
    def NClusters(self):
        return self._nClusters
    
    def IterateClusters(self):
        for key in self._clusterMembers.keys():
            yield key

    def IterateClusterMembers(self, clusterKey):
        for member in self._clusterMembers[clusterKey]:
            yield member

    def CanUnion(self, left, right):
        return self.Find(left) != self.Find(right)