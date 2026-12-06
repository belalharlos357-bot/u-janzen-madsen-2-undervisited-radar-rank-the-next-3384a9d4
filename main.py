import os,json,math
from statistics import median as md,linear_regression as l
V=1.1,22,2.8,.041,.13,.028,-.12,.59,.37,.69
T=(8,-984,0,(0,351,0,7)),(8,-984,0,(0,366,0,(9,236,5,9))),(8,-984,0,(0,375,0,(1,9,5,10))),(8,-1324,0,(0,375,0,7)),(8,-1324,0,(9,248,1,(6,18,11,7))),(8,-1721,0,(0,366,0,6)),(2,18,(8,-984,-1,(0,387,-1,10)),(4,192,(9,179,7,19),7)),(2,3,(4,423,0,(9,248,0,11)),(6,3318,(8,-528,7,12),0)),(1,9,0,6),(1,9,0,(6,3318,(8,-357,6,9),0)),(1,9,0,(6,3318,(8,-656,5,9),0))
def sr(s):
 G=s.get("games",[]);F=[sl([math.log(t+5)for t in d])for g in G if g.get("visits",0)>=25e3 and len(d:=g.get("daily_visits")or[])>1];dr=md(F)if len(F)>19 else 0;o=[]
 for g in G:
  v=g.get("visits",25e3)
  if v>=25e3:continue
  a=g.get("daily_visits")or[0];j=g.get("days_since_release")or len(a)
  d=a[-j:] if j>0 else a;n=len(d);y=[math.log(t+5)for t in d];l=sum(d[-3:])/min(n,3);m=1e5-v;so=1/(1+math.exp(2.24-8*(g.get("favorites",0)+10)/(v+250)-.12*g.get("avg_session_min",0)));c=l;z=sum((c:=c*(1+dr+(sl(y)-dr)*n/(n+6)*math.exp(-t/(4+9*so))))for t in range(1,31));lo,hi=.8,2
  for _ in range(14):u=(lo+hi)/2;lo,hi=(u,hi) if max(l,1)*u*(u**30-1)/(u-1)<m else (lo,u)
  o+=[(g["id"],[l/(max(d) or 1),(dr+(sl(y)-dr)*n/(n+12))*so,1-(lo+hi)/2+(sl(y)if n<5 else md((y[j]-y[i])/(j-i)for j in range(n)for i in range(j))),n,max(d[-7:])/(sum(d[-7:])or 1),(n<=4)*so,min((max(d)-md(d))/(md(d)+10),99),math.log(l*30/m+.02),math.log(max(z,0)/m+1e-6),(g.get("favorites",0)+10)/(v+250)*10])]
 return o,dr
def sl(y):return l(range(len(y)),y)[0]if len(y)>1 else 0
def solve(s):
 W=[1/math.log2(i+2)for i in range(10)];D=[sum(W[:k])for k in range(11)];r,dr=sr(s)
 if dr<-.015 or not r:return {"ranked":[]}
 p=[]
 for _,x in r:
  F=-3.5
  for t in T:
   while type(t)==tuple:t=t[2+(x[t[0]]*540>t[1])]
   F+=2*abs(s:=(t*2-7)/31)*s
  a=.65/(1+math.exp(-F))+.35/(1+math.exp(2.6-sum(x[i]*V[i]for i in range(10))));p+=[max(a-.57*(a*(1-a)/x[3])**.5,0)if dr<-.008 and x[3]<=5 else a]
 j=sorted((-p[i],r[i][0])for i in range(len(p)));k=[1/(1+((1-max(-a,1e-6))/max(-a,1e-6))**1.25)for a,_ in j];L=min(10,len(k));s2=[1]+[0]*10;a=[s2]*(L+1)
 for i in range(len(k)-1,-1,-1):
  c=k[i];s2=[s2[t]*(1-c)+s2[t-1]*c*(t>0)for t in range(10)]+[s2[10]+c*s2[9]];a[min(i,L)]=s2
 w=[a[0][0]*5];ss=[(1,0,0)]
 for x in range(1,L+1):
  c=k[x-1];ss=[(t*(1-c),g,h)for t,g,h in ss]+[(t*c,g+W[x-1],h+1)for t,g,h in ss];w+=[sum(t*a[x][y]*2*min(int(g/D[max(x,min(h+y,10))]*5+1e-9),3)for t,g,h in ss for y in range(11))]
 x=max(i for i in range(len(w))if w[i]>=max(w)-.2)or 1;return {"ranked":[j[i][1]for i in range(x)]}
if __name__=="__main__":
 i=os.getenv("INPUT_DIR","/input");o=os.getenv("OUTPUT_DIR","/output")
 for f in os.listdir(i):
  if f[-3:]==".in":json.dump(solve(json.load(open(i+"/"+f))),open(o+"/"+f[:-2]+"out","w"))