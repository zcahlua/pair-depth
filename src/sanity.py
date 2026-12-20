"""No case IO, third-party packages or binding to real chemical data."""
import sys
import unittest
from pathlib import Path
if __name__=='__main__' and not getattr(globals().get('__loader__'),'archive',None):
    sys.path.insert(0,str(Path(__file__).resolve().parent))

from server import symbolic as sg
from observe import state
from partitions import coarsen,join,blocked
import metrics
from mini_host import MicroHost
import second_pass
import countercheck
from copy import deepcopy
from itertools import product


def toy(n,edges,mark=None,raw=False):
    c=[(0,)]*n
    h=[0]*n
    if mark is not None:
        h[mark]=999999
    labels={}
    for e in edges:
        u,v=sg.pair(*e[:2])
        if (u,v) in labels or u==v:
            raise AssertionError("bad toy")
        labels[u,v]=(e[2] if len(e)==3 else 0,)
    return sg.Frame(c,[(u,v,labels[u,v]) for u,v in sorted(labels)],h,raw_colors=raw)


def cy(n):
    return [(i,(i+1)%n) for i in range(n)]


def checked(g,**kw):
    row=state(g,**kw)
    table,flags=metrics.result(row)
    second_pass.check(row)
    return row,table,flags


class Algebra(unittest.TestCase):
    def test_path(self):
        checked(toy(1,[]))
        checked(toy(4,[(0,1),(2,3)]))
        for k in (3,4,5,6,7):
            row,t,_=checked(toy(k,cy(k)))
            self.assertEqual(row["dec"]["S8"],k)
            self.assertEqual(row["dec"]["M8"],k)
            self.assertEqual(row["dec"]["directed"],k)

    def test_square_and_shared_hexagons(self):
        for pairs in (cy(4)+[(1,4),(4,5),(5,6),(6,7),(7,8),(8,1)],
                      cy(3)+[(1,3),(3,4),(4,5),(5,6),(6,7),(7,1)],
                      cy(3)+[(2,3),(3,4),(4,5),(5,6),(6,0)],
                      cy(4)+[(2,4),(4,5),(5,6),(6,7),(7,1)]):
            n=1+max(max(k) for k in pairs)
            row,_,_=checked(toy(n,pairs))
            self.assertTrue(row["geom"]["small"])
            self.assertEqual(row["dec"]["S17"],len(pairs))

    def test_paired_triangles_switches(self):
        e=[(0,1),(1,2),(2,0),(0,3),(3,4),(4,0),(1,5),(5,6),(6,7),(7,3)]
        row,_,_=checked(toy(8,e))
        self.assertTrue(row["geom"]["mixed_hex"])
        self.assertNotIn("M8",row["dec"])
        row,_,_=checked(toy(7,[(0,i) for i in range(1,7)]+[(1,2),(3,4),(5,6)]))
        self.assertEqual(row["geom"]["deg"],6)
        self.assertNotIn("S17",row["dec"])
        self.assertIn("directed",row["dec"])

    def test_delay(self):
        edges=cy(8)
        for i in (0,2,4,6):
            path=[i]+list(range(8+2*i,12+2*i))+[i+1]
            edges.extend(zip(path,path[1:]))
        r,m,_=checked(toy(24,edges,0))
        self.assertTrue(r["geom"]["E"])
        self.assertGreater(m["E2/native"]["depth3"],0)
        self.assertGreater(m["increment_detail"]["ring2"],0)

    def test_both_charges(self):
        g=toy(8,[(i,j+4,(0,0,1,2)[(j-i)%4]) for i,j in product(range(4),repeat=2)])
        r,m,a=checked(g)
        self.assertTrue(r["geom"]["shared4"])
        self.assertGreater(m["E2/native"]["paid2"],0)
        self.assertEqual(a["C2"],1)
        self.assertEqual(m["increment_detail"]["ring2"],0)
        forged=deepcopy(r)
        forged["u"]["P"][1]=forged["u"]["P"][2]
        with self.assertRaises(ValueError):
            second_pass.check(forged)
        forged["u"]["P"]=forged["u"]["P"][:1]
        with self.assertRaises(ValueError):
            blocked(forged)

    def test_depth_compared_to_the_independent_automaton(self):
        for k in (1,2,3):
            grid=countercheck.graph(k)
            ids={v:i for i,v in enumerate(grid)}
            edges=[(ids[x],ids[y],lab) for x in grid for y,lab in grid[x].items() if ids[x]<ids[y]]
            g=toy(len(ids),edges)
            r,m,_=checked(g)
            aa,bb=[g.bonds.index(sg.pair(ids['A',0,0],ids['B',0,j])) for j in (0,1)]
            for key in ("u","d"):
                weak,paid,fast=metrics.profile(r[key],aa,bb)
                self.assertEqual((weak,paid,fast),(-1,k,3*k+1))

    def test_block_vs_pair(self):
        a=[0,1,1]
        c=[0,0,1]
        self.assertEqual(coarsen(a,c),[0,0,0])
        self.assertEqual(join(a,c),[0,1,2])


if __name__=='__main__':
    unittest.main(verbosity=2)
