"""Выполнить командой python -m unittest -v (после установки зависимостей)."""
import unittest
import numpy as np
from model import (T0, TEMP, Q, X, END, N, KNOTS, D, forward, matrix,
                   reference, masks, solve)


class HeatTest(unittest.TestCase):
    def test_equilibrium(self):
        t, final, defect=forward(np.zeros_like,50,10)
        np.testing.assert_allclose(t,T0)
        np.testing.assert_allclose(final,T0)
        self.assertEqual(defect,0.)

    def test_energy(self):
        t, final, defect=forward()
        self.assertLess(abs(defect),1.e-4)
        self.assertAlmostEqual(np.trapezoid(final,dx=1/(len(final)-1)), 357.75, places=7)
        self.assertEqual(t.shape,(len(X),END))

    def test_two_independent_solvers(self):
        v=reference(KNOTS)
        measured=forward(lambda t: np.interp(t,KNOTS,v))[0]
        predicted=T0+TEMP*(matrix()@(v[1:]/Q))
        self.assertLess(np.max(abs(measured.ravel()-predicted)),.005)

    def test_causality(self):
        A=matrix()[:2*END]
        mask=np.tile(np.arange(END)<115,2)
        self.assertEqual(np.linalg.matrix_rank(A), N)
        self.assertEqual(np.linalg.matrix_rank(A[mask]),N-1)
        self.assertTrue(np.all(A[mask,-1]==0))
        self.assertEqual(len(masks()['gap']),210)

    def test_inverse(self):
        A=matrix()[:2*END]
        p=reference(KNOTS[1:])/Q
        y=A@p
        np.testing.assert_allclose(solve(A,y,0),p,atol=1.e-12)
        reg=1.e-5
        u=solve(A,y,reg)
        self.assertLess(np.linalg.norm(A.T@(A@u-y)+reg*D.T@D@u),1.e-12)


if __name__=='__main__':
    unittest.main()
