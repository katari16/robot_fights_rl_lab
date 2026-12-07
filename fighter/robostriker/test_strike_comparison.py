import unittest
import numpy as np
from compare_strikes import paired_rates

class StrikeComparisonTest(unittest.TestCase):
    def test_equal_rates_with_different_bout_lengths(self):
        b=np.array([[1.,2.,10.],[2.,4.,20.]])
        c=2*b
        bounds=paired_rates([b],[c],samples=100)
        np.testing.assert_array_equal(bounds,[[0.,0.],[0.,0.]])

    def test_extra_left_contacts_have_positive_interval(self):
        b=np.array([[1.,2.,10.],[2.,4.,20.]])
        c=b.copy();c[:,0]+=1
        bounds=paired_rates([b],[c],samples=100)
        self.assertGreater(bounds[0][0],0)
        self.assertEqual(bounds[1],[0.,0.])

if __name__=='__main__':unittest.main()
