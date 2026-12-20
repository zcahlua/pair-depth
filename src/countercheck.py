"""Independent finite tests on fixed abstract graphs. No external data or model.
Uses a partition automaton (Dijkstra), not the weak-saturation algorithm.
Names are used to build edges and check assertions, never as colors.
"""
import heapq
from collections import Counter, deque
from itertools import product, count


def demand(ok, label):
    if not ok:
        raise AssertionError(label)


def graph(k):
    assert k in (1, 2, 3, 4, 6, 8)
    # Role names, offsets, and rule: matching, full, red-diagonal, fan.
    g = {}
    for i in range(k + 1):
        rules = [('A',0,'B',0,'R' if i==k else 'F')]
        if i < k:
            rules.extend([('A',0,'P',0,'M'), ('P',0,'Q',0,'R'), ('Q',0,'A',1,'M'),
                          ('B',0,'W',0,'M'), ('W',0,'B',1,'M'),
                          ('H',0,'P',0,'F'), ('H',0,'W',0,'F'),
                          ('K',0,'Q',0,'F'), ('K',0,'W',0,'F')])
        for l,p,r,q,rule in rules:
            for a,b in product(range(1 if l in 'HK' else 2),range(2)):
                if rule=='M' and a!=b:
                    continue
                x,y=(l,i+p,a),(r,i+q,b)
                demand(y not in g.setdefault(x,{}),'duplicate edge')
                g[x][y]=g.setdefault(y,{}).setdefault(x,int(rule=='R' and a==b))
    demand(len(g)==12*k+4 and sum(map(len,g.values()))==48*k+8,'size')
    demand(max(map(len,g.values()))==4 and all(not(g[x].keys() & g[y].keys())
                                                  for x in g for y in g[x]),'shape')
    return g


def distances(g):
    out={}
    for x in g:
        row={x:0}
        q=deque([x])
        while q:
            v=q.popleft()
            for y in g[v]:
                if y not in row:
                    row[y]=1+row[v]
                    q.append(y)
        demand(len(row)==len(g),'connectivity')
        out[x]=row
    return out


def compress(it):
    ids={}
    return tuple(ids.setdefault(v,len(ids)) for v in it)


class Direct:
    def __init__(self,k,directed=False,full=False):
        g=graph(k)
        d=distances(g)
        self.directed=directed
        pairs=[(x,y) for x in g for y in g if (directed or x<=y) and
               (full or d[x][y]<=2)]
        self.pairs=pairs
        ids={p:i for i,p in enumerate(pairs)}
        def at(x,y):
            return ids[(x,y) if directed or x<=y else (y,x)]
        self.index=at
        self.e,self.f=[at(('A',0,0),('B',0,b)) for b in (0,1)]
        self.initial=compress((d[x][y],g[x].get(y,-1)) for x,y in pairs)
        self.rows=[[(d[x][w],d[w][y],at(x,w),at(w,y))
                    for w in g if full or max(d[x][w],d[w][y])<=2] for x,y in pairs]
        # The old wording about a *fixed* witness is false.
        demand([d['W',0,0]['B',0,b] for b in (0,1)]==[1,3] and
               d['A',0,0]['W',0,0]==2,'fixed witness test')
        self.cross=[]
        phi={}
        def add(l,i,r,j,h):
            phi[l,i,r,j]=h
        for i in range(k+1):
            add('A',i,'B',i,3*i+1 if i else 0)
            if i==k:
                continue
            add('A',i,'W',i,3*i+1)
            add('P',i,'B',i,3*i+1)
            add('P',i,'W',i,3*i+2)
            add('Q',i,'W',i,3*i+2)
            add('A',i+1,'W',i,3*i+3)
            add('Q',i,'B',i+1,3*i+3)
        found=set()
        for x in g:
            for y in g:
                if x[0] not in "APQ" or y[0] not in "BW" or d[x][y]>2:
                    continue
                key=x[:2]+y[:2]
                found.add(key)
                if x[2]==0 and y[2]==0:
                    t=x[1]+int(x[0]=='Q')
                    yy=(*y[:2],1)
                    self.cross.append((t,phi[key],at(x,y),at(x,yy)))
                    if directed:
                        self.cross.append((t,phi[key],at(y,x),at(yy,x)))
        demand(found==set(phi),'all cross roles')
        # Check the Lipschitz potential on all actual witness dependencies.
        if not full:
            def height(x,y):
                return phi.get(x[:2]+y[:2],phi.get(y[:2]+x[:2]))
            for (x,y),rows in zip(pairs,self.rows):
                h=height(x,y)
                if h is None:
                    continue
                for _,_,a,b in rows:
                    for leg in (a,b):
                        hh=height(*pairs[leg])
                        demand(hh is None or abs(hh-h)<=1,'height transition')
        self.k=k

    def update(self,z,strong):
        def state(j):
            (x,y),rows=self.pairs[j],self.rows[j]
            # Count (side, distance at each endpoint, leg color) directly.
            marg=Counter()
            joint=Counter()
            for p,q,l,r in rows:
                marg[0,p,q,z[l]]+=1
                marg[1,p,q,z[r]]+=1
                if strong:
                    if self.directed:
                        joint[p,q,z[l],z[r]]+=1
                    else:
                        # Target distance is retained. Sorting p,q suffices.
                        joint[min(p,q),max(p,q),min(z[l],z[r]),max(z[l],z[r])]+=1
            m=frozenset(marg.items())
            if not self.directed:
                rev=frozenset(((1-s,q,p,c),n) for (s,p,q,c),n in marg.items())
                m=frozenset([m,rev])
            return z[j],m,frozenset(joint.items())
        return compress(state(j) for j in range(len(z)))

    def independent_minimum(self):
        # All possible words are represented. A state reappearing at a larger
        # lexicographic cost cannot improve any continuation.
        serial=count()
        best={self.initial:(0,0)}
        queue=[(0,0,next(serial),self.initial)]
        while queue:
            b,t,_,state=heapq.heappop(queue)
            if best[state]!=(b,t):
                continue
            if state[self.e]!=state[self.f]:
                return (b,t)
            for strong in (0,1):
                nxt=self.update(state,strong)
                cost=(b+strong,t+1)
                if nxt not in best or cost<best[nxt]:
                    best[nxt]=cost
                    heapq.heappush(queue,(*cost,next(serial),nxt))
            demand(len(best)<10000,'finite fixture size guard')
        return None

    def test_word(self,word):
        z=self.initial
        n=0
        for t,ch in enumerate(word,1):
            n+=int(ch=='F')
            z=self.update(z,ch=='F')
            for stage,phi,a,b in self.cross:
                if z[a]!=z[b]:
                    demand(stage+n>=self.k,'block lower')
                    demand(phi+t>=3*self.k+1,'time lower')
            if z[self.e]!=z[self.f]:
                return t
        return None


def run():
    for k in (1,2,3,4,6,8):
        for di in (False,True):
            m=Direct(k,di)
            expected=3*k+1
            opt=m.independent_minimum() if k<=3 else None
            if k<=3:
                demand(opt==(k,expected),'min schedule')
            t=m.test_word('WWF'*k+'W')
            strong=m.test_word('F'*expected)
            demand(t==strong==expected,'exact total rounds')
            print('k',k,'directed',int(di),'automaton',opt or 'skip','WWF*+W',t,'all F',strong)
    for k in (1,2,3):
        for di in (False,True):
            best=Direct(k,di,True).independent_minimum()
            demand(best[0]==k.bit_length(),'full distance comparator')
            print('all pairs, exact distances',k,'directed',int(di),'minimum charged',best[0])
    print('PASS: fixed handmade cases, no molecule inputs')


if __name__=='__main__':
    run()
