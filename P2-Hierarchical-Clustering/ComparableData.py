from IComparable import IComparable

class ComparableData(IComparable):

    def __init__(self, data, order):
        self._data = data
        self._order = order

    # override
    def CompareTo(self, other):
        if not isinstance(other, ComparableData):
            raise Exception("ComparableData.py:Must compare data to instance of ComparableData")
        return self.Order() - other.Order()
    
    def Data(self):
        return self._data
    
    def Order(self):
        return self._order