'Causal open-interest cohort estimates from supplied bars. Estimates are not disclosed positions.'
from __future__ import annotations

import base64

import math

import re

import time

import numpy as np

from pydantic import BaseModel, Field, model_validator

VERSION = 'cohort-oi-2.1'

LEVERAGE = [2., 3., 5., 10., 20., 50., 75., 100.]

PRIOR = [.05, .10, .20, .25, .20, .12, .05, .03]

class Point(BaseModel):
    timestamp: int = Field(gt=0)
    price: float = Field(gt=0,le=1e9, allow_inf_nan=False)
    high: float = Field(gt=0,le=1e9, allow_inf_nan=False)
    low: float = Field(gt=0,le=1e9, allow_inf_nan=False)
    open: float | None = Field(default=None, gt=0,le=1e9, allow_inf_nan=False)
    volume: float = Field(default=0, ge=0,le=1e18, allow_inf_nan=False)
    buy_volume: float | None = Field(default=None, ge=0,le=1e18, allow_inf_nan=False)
    vwap: float | None = Field(default=None, gt=0,le=1e9, allow_inf_nan=False)
    open_interest: float | None = Field(default=None, ge=0,le=1e18, allow_inf_nan=False)
    oi_timestamp: int | None = None
    funding_rate: float | None = Field(default=None, allow_inf_nan=False)
    funding_timestamp: int | None = None
    mark_price: float | None = Field(default=None, gt=0,le=1e9, allow_inf_nan=False)
    mark_timestamp: int | None = None
    long_short_ratio: float | None = Field(default=None, gt=0,le=1e9, allow_inf_nan=False)
    @model_validator(mode='after')
    def coherent(self):
        if self.high < self.low or not self.low <= self.price <= self.high: raise ValueError('price must lie within low/high')
        if self.buy_volume is not None and self.buy_volume > self.volume * (1 + 1e-8): raise ValueError('buy_volume exceeds total volume')
        for ts in (self.oi_timestamp,self.mark_timestamp,self.funding_timestamp):
            if ts is not None and ts > self.timestamp: raise ValueError('future source timestamp: causal inputs required')
        return self

class Venue(BaseModel):
    exchange: str = Field(pattern=r'^[a-z0-9_-]{2,24}$')
    native_symbol: str = ''
    points: list[Point] = Field(min_length=1, max_length=2100)
    @model_validator(mode='after')
    def ordered(self):
        if any(a.timestamp >= b.timestamp for a,b in zip(self.points,self.points[1:])):raise ValueError('timestamps must strictly increase per venue')
        return self

class Actual(BaseModel):
    timestamp: int = Field(gt=0)
    price: float = Field(gt=0,le=1e9,allow_inf_nan=False)
    quantity: float = Field(gt=0,le=1e18,allow_inf_nan=False)
    exchange: str
    position_side: str = Field(pattern=r'^(long|short|unknown)$')
    raw_side: str = ''
    price_kind: str = Field(default='unknown',pattern=r'^(bankruptcy|execution|order|unknown)$')

class Params(BaseModel):
    price_bins: int = Field(default=256,ge=64,le=384)
    price_range: float = Field(default=.20,ge=.03,le=.65)
    maintenance_margin: float = Field(default=.005,ge=.0001,le=.02)
    venue_maintenance_margin: dict[str, float] = Field(default_factory=dict)
    closing_fee: float = Field(default=.0006,ge=0,le=.005)
    smoothing_bins: float = Field(default=.65,ge=0,le=4)
    carry_in_entry_spread: float = Field(default=.04,ge=.01,le=.20)
    turnover_fraction: float = Field(default=.01,ge=0,le=.1)
    leverages: list[float] = Field(default_factory=lambda:LEVERAGE.copy(),min_length=1,max_length=16)
    leverage_weights: list[float] = Field(default_factory=lambda:PRIOR.copy(),min_length=1,max_length=16)
    @model_validator(mode='after')
    def priors(self):
        if len(self.leverages)!=len(self.leverage_weights): raise ValueError('leverage weights length mismatch')
        if any(not math.isfinite(x) or x<=1 or x>100 for x in self.leverages):raise ValueError('leverage must be in (1,100]')
        if any(not math.isfinite(x) or x<0 for x in self.leverage_weights) or sum(self.leverage_weights)<=0:raise ValueError('invalid leverage weights')
        if max(self.leverages)*(self.maintenance_margin+self.closing_fee)>=1:raise ValueError('margin and fee exceed initial margin at maximum leverage')
        if len(self.venue_maintenance_margin)>8:raise ValueError('maximum 8 venue margin assumptions')
        for exchange,margin in self.venue_maintenance_margin.items():
            if not re.fullmatch(r'[a-z0-9_-]{2,24}',exchange) or not math.isfinite(margin) or not .0001<=margin<=.02 or max(self.leverages)*(margin+self.closing_fee)>=1:
                raise ValueError('invalid venue margin assumption')
        return self

class ModelInput(BaseModel):
    symbol: str = Field(pattern=r'^[A-Za-z0-9_:/-]{2,48}$')
    venues: list[Venue] = Field(min_length=1,max_length=8)
    actual: list[Actual] = Field(default_factory=list,max_length=20000)
    generated_at: int | None = None
    params: Params = Field(default_factory=Params)
    meta: dict = Field(default_factory=dict)
    @model_validator(mode='after')
    def limits(self):
        if len({v.exchange for v in self.venues})!=len(self.venues):raise ValueError('duplicate venue')
        if sum(len(v.points) for v in self.venues)>12000:raise ValueError('maximum 12000 input rows')
        timestamps=[p.timestamp for v in self.venues for p in v.points]
        if max(timestamps)-min(timestamps)>7*86400000:raise ValueError('maximum historical span is 7 days')
        if self.generated_at and any(p.timestamp>self.generated_at for v in self.venues for p in v.points):raise ValueError('future observations')
        return self

def liquidation_prices(entry,leverage,margin,side):
    # Isolated linear-contract scenario with no extra collateral or tier deduction.
    return entry*(1-1/leverage)/(1-margin) if side=='long' else entry*(1+1/leverage)/(1+margin)

def compute_liquidation_map(body:ModelInput,gpu=False):
    started=time.perf_counter(); xp=np
    # Cohort evolution is causal and sequential. Keep it on the CPU; batch the
    # dense price/time field on CUDA instead of launching kernels for every row.
    host=np.asarray
    par=body.params
    latest=max(p.timestamp for v in body.venues for p in v.points)
    usable=[v for v in body.venues if sum(p.open_interest is not None for p in v.points)>=6 and latest-v.points[-1].timestamp<=900000]
    if not usable:raise ValueError('At least 6 historical price/OI observations on one venue are required')
    all_points=[p for v in usable for p in v.points]
    interval=300000
    first=min(p.timestamp//interval*interval for p in all_points)
    last=max(p.timestamp for p in all_points)
    # Bound transport/render cost for long histories, without looking ahead in time.
    time_step=interval*max(1,math.ceil(((last-first)//interval+1)/720))
    times=list(range(first,last+1,time_step))
    if times[-1] < last: times.append(last)
    T=len(times); B=par.price_bins
    current=float(np.median([v.points[-1].price for v in usable]))
    lower=min(current*(1-par.price_range),min(p.low for p in all_points)*.98)
    upper=max(current*(1+par.price_range),max(p.high for p in all_points)*1.02)
    edges=np.geomspace(lower,upper,B+1); centers=np.sqrt(edges[:-1]*edges[1:])
    grid=xp.zeros((2,T,B),dtype=xp.float64); prior_grid=xp.zeros((2,T,B),dtype=xp.float64); qualified=xp.zeros((T,B),dtype=xp.float64)
    real=xp.zeros((3,T,B),dtype=xp.float64)
    lev=xp.asarray(par.leverages,dtype=xp.float64)
    base_prior=xp.asarray(par.leverage_weights,dtype=xp.float64);base_prior/=base_prior.sum()
    loglo=math.log(lower);dlog=(math.log(upper)-math.log(lower))/B
    def scatter(out,px,amount):
        idx=xp.floor((xp.log(px)-loglo)/dlog).astype(xp.int32)
        keep=(idx>=0)&(idx<B)&xp.isfinite(amount)&(amount>0)
        xp.add.at(out,xp.clip(idx,0,B-1),xp.where(keep,amount,0))
    coverage=[]; totals=[]; candle_by_time={}; snapshots=[]
    for venue in usable:
        pts=venue.points
        capacity=(len(pts)*3+33)*len(par.leverages)
        lp=xp.zeros(capacity);sp=xp.zeros(capacity);ql=xp.zeros(capacity);qs=xp.zeros(capacity);cq=xp.zeros(capacity);is_prior=xp.zeros(capacity,dtype=bool)
        length=0;previous_oi=None;previous_mark=None;last_index=-1;inferred=0.;baseline=0.
        mark_rows=0;oi_rows=0;funding_rows=0;gap_rows=0;growth_mismatch_rows=0
        def add(entry,qty,confidence,spread,funding,carry_in=False):
            nonlocal length
            offsets=xp.linspace(-spread,spread,33) if carry_in else xp.asarray([-spread,0,spread])
            weights=xp.exp(-.5*(offsets/(spread*.5))**2) if carry_in else xp.asarray([.25,.5,.25])
            weights/=weights.sum()
            entries=entry*xp.exp(offsets)
            values=xp.repeat(entries,len(par.leverages)); levels=xp.tile(lev,len(offsets))
            prior=xp.tile(base_prior,len(offsets))*xp.repeat(weights,len(par.leverages))
            # Funding is a bounded scenario hint for leverage, not a split of matched OI.
            tilt=max(-.15,min(.15,(funding or 0)*100))
            stress=xp.log(levels)/math.log(100)
            wl=prior*xp.exp(tilt*stress);ws=prior*xp.exp(-tilt*stress)
            n=len(values);sl=slice(length,length+n)
            margin=par.venue_maintenance_margin.get(venue.exchange,par.maintenance_margin)+par.closing_fee
            lp[sl]=liquidation_prices(values,levels,margin,'long')
            sp[sl]=liquidation_prices(values,levels,margin,'short')
            if carry_in:
                # Current OI contains surviving positions only. Truncate impossible
                # carry-in liquidation levels and normalize each matched side.
                wl*=lp[sl]<entry;ws*=sp[sl]>entry
            ql[sl]=qty*wl/wl.sum();qs[sl]=qty*ws/ws.sum();cq[sl]=confidence
            is_prior[sl]=carry_in
            length+=n
        for p in pts:
            ti=min(T-1,math.ceil((p.timestamp-first)/time_step))
            if p.open_interest is None or (p.oi_timestamp and p.timestamp-p.oi_timestamp>1800000):gap_rows+=1;continue
            oi=p.open_interest; oi_rows+=1;funding_rows+=p.funding_rate is not None
            mark_fresh=p.mark_price is not None and (p.mark_timestamp is None or p.timestamp-p.mark_timestamp<=900000)
            mark=p.mark_price if mark_fresh else p.price;mark_rows+=mark_fresh
            if last_index>=0 and ti>last_index:
                end_gap=min(ti,last_index+1+1800000//time_step)
                grid[:,last_index+1:end_gap]+=snapshots[-1][0][:,None,:]
                qualified[last_index+1:end_gap]+=snapshots[-1][1][None,:]
                prior_grid[:,last_index+1:end_gap]+=snapshots[-1][2][:,None,:]
            if previous_oi is None:
                # Carry-in positions have unknown entries. Seed a broad, low-quality prior.
                spread=max(par.carry_in_entry_spread,min(.20,(p.high-p.low)/p.price*2))
                add(p.price,oi,.20,spread,p.funding_rate,carry_in=True);baseline=oi
            else:
                if oi<previous_oi and previous_oi>0:
                    ql[:length]*=oi/previous_oi;qs[:length]*=oi/previous_oi
                if previous_mark is not None:
                    ql[:length]*=(lp[:length]<min(mark,previous_mark))
                    qs[:length]*=(sp[:length]>max(mark,previous_mark))
                delta=max(0.,oi-previous_oi)
                growth_mismatch_rows+=delta>p.volume+1e-8
                observable_delta=min(delta,p.volume)
                # A small explicitly assumed turnover prior; zero disables it.
                churn=min(oi*.05,p.volume*par.turnover_fraction)
                survive=max(0.,1-churn/max(oi,1e-30))
                ql[:length]*=survive;qs[:length]*=survive
                available_long=xp.maximum(0.,oi-ql[:length].sum())
                available_short=xp.maximum(0.,oi-qs[:length].sum())
                fresh=xp.minimum(observable_delta+churn,xp.minimum(available_long,available_short))
                if fresh>0:
                    spread=max(.0005,min(.015,(p.high-p.low)/p.price/4))
                    observed_share=observable_delta/max(observable_delta+churn,1e-30)
                    quality=.30+.30*observed_share-(.07 if p.mark_price is None else 0)
                    add(p.vwap or p.price,fresh,quality,spread,p.funding_rate);inferred+=min(float(fresh),observable_delta)
            previous_oi=oi;previous_mark=mark
            cell=xp.zeros((2,B));uncertain=xp.zeros((2,B));quality=xp.zeros(B)
            identified=~is_prior[:length]
            scatter(cell[0],lp[:length],ql[:length]*lp[:length]*identified);scatter(cell[1],sp[:length],qs[:length]*sp[:length]*identified)
            scatter(uncertain[0],lp[:length],ql[:length]*lp[:length]*is_prior[:length]);scatter(uncertain[1],sp[:length],qs[:length]*sp[:length]*is_prior[:length])
            scatter(quality,lp[:length],ql[:length]*lp[:length]*cq[:length]*identified);scatter(quality,sp[:length],qs[:length]*sp[:length]*cq[:length]*identified)
            # Overwrite this venue's intra-bucket contribution, never overwrite other venues.
            if last_index==ti:
                grid[:,ti]-=snapshots[-1][0];qualified[ti]-=snapshots[-1][1];prior_grid[:,ti]-=snapshots[-1][2]
            grid[:,ti]+=cell;qualified[ti]+=quality;prior_grid[:,ti]+=uncertain
            if last_index==ti:snapshots[-1]=(cell,quality,uncertain)
            else:snapshots.append((cell,quality,uncertain))
            last_index=ti
            candle_by_time.setdefault(ti,{}).setdefault(venue.exchange,[]).append(p)
        if last_index>=0 and last_index<T-1:
            end_gap=min(T,last_index+1+1800000//time_step)
            grid[:,last_index+1:end_gap]+=snapshots[-1][0][:,None,:];qualified[last_index+1:end_gap]+=snapshots[-1][1][None,:]
            prior_grid[:,last_index+1:end_gap]+=snapshots[-1][2][:,None,:]
        snapshots=[]
        active_long=float(host(ql[:length].sum()));active_short=float(host(qs[:length].sum()))
        totals.append({'exchange':venue.exchange,'oi_base':previous_oi,'modelled_long_base':active_long,'modelled_short_base':active_short,
          'unlocated_long_base':max(0.,(previous_oi or 0)-active_long),'unlocated_short_base':max(0.,(previous_oi or 0)-active_short),
          'carry_in_base':baseline,'inferred_new_base':inferred,
          'identified_long_base':float(ql[:length][~is_prior[:length]].sum()),
          'identified_short_base':float(qs[:length][~is_prior[:length]].sum())})
        coverage.append({'exchange':venue.exchange,'rows':len(pts),'oi_rows':oi_rows,'mark_rows':mark_rows,'funding_rows':funding_rows,
          'gap_rows':gap_rows,'oi_growth_exceeds_volume_rows':growth_mismatch_rows,'last_price_at':pts[-1].timestamp,'last_oi_at':next((p.oi_timestamp or p.timestamp for p in reversed(pts) if p.open_interest is not None),None),
          'history_hours':(pts[-1].timestamp-pts[0].timestamp)/3600000})
    # A bankruptcy/order price is not an executed market price. Anchor the event
    # to the last available causal mark/trade observation, retain reported price.
    events=[];venue_by_name={v.exchange:v for v in usable}
    for ev in body.actual:
        kind=ev.price_kind if ev.price_kind!='unknown' else ('bankruptcy' if ev.exchange=='bybit' else 'execution' if ev.exchange=='binance' else 'unknown')
        reference=None;reference_kind=None
        if kind=='execution':reference=ev.price;reference_kind='execution'
        elif ev.exchange in venue_by_name:
            vp=venue_by_name[ev.exchange].points
            k=int(np.searchsorted([p.timestamp for p in vp],ev.timestamp,side='right'))-1
            if k>=0 and ev.timestamp-vp[k].timestamp<=600000:
                reference=vp[k].mark_price or vp[k].price
                reference_kind='causal_mark_proxy' if vp[k].mark_price else 'causal_trade_proxy'
        if reference is None:continue
        ti=(ev.timestamp-first)//time_step;pi=int((math.log(reference)-loglo)/dlog)
        if 0<=ti<T and 0<=pi<B:
            real[{'long':0,'short':1,'unknown':2}[ev.position_side],ti,pi]+=ev.quantity*reference
            events.append({'timestamp':ev.timestamp,'price':reference,'reported_price':ev.price,
              'price_kind':kind,'reference_kind':reference_kind,'exchange':ev.exchange,
              'position_side':ev.position_side,'quantity':ev.quantity})
    if gpu:
        raise ValueError("This archive qualifies the CPU path only.")
        grid=xp.asarray(grid);qualified=xp.asarray(qualified);prior_grid=xp.asarray(prior_grid)
        host=xp.asnumpy
    if par.smoothing_bins>0:
        radius=math.ceil(3*par.smoothing_bins);xx=xp.arange(-radius,radius+1);kernel=xp.exp(-.5*(xx/par.smoothing_bins)**2);kernel/=kernel.sum()
        for arr in (grid,qualified,prior_grid):
            padded=xp.pad(arr,[(0,0)]*(arr.ndim-1)+[(radius,radius)],mode='edge')
            smooth=xp.zeros_like(arr)
            for k in range(len(kernel)):smooth+=padded[...,k:k+B]*kernel[k]
            arr[:]=smooth
    amounts=grid.sum(axis=0);confidence=xp.where(amounts>0,qualified/xp.maximum(amounts,1e-30),0)
    host_grid=np.maximum(host(grid),0);host_prior=np.maximum(host(prior_grid),0);host_real=np.asarray(real);host_confidence=np.clip(host(confidence),0,1)
    def encode(a):return base64.b64encode(np.asarray(a,dtype='<f4').tobytes()).decode('ascii')
    # Price-reach scenarios are distinct from liquidation likelihood. Use
    # causal historical returns with a block bootstrap, never actual events.
    price_series=[];previous_ti=None
    for ti,by_venue in sorted(candle_by_time.items()):
        if previous_ti is not None and ti!=previous_ti+1:price_series=[]
        previous_ti=ti
        price_series.append(float(np.median([values[-1].price for values in by_venue.values()])))
    returns=np.diff(np.log(price_series));reach=None
    if len(returns)>=24:
        rng=np.random.default_rng(271828);paths=4096;steps=math.ceil(4*3600000/time_step);block=min(6,len(returns))
        starts=rng.integers(0,len(returns)-block+1,size=(paths,math.ceil(steps/block)))
        indices=(starts[:,:,None]+np.arange(block)).reshape(paths,-1)[:,:steps]
        sampled=xp.asarray(returns[indices]);walk=xp.cumsum(sampled,axis=1)
        lows=host(xp.minimum(walk.min(axis=1),0));highs=host(xp.maximum(walk.max(axis=1),0))
        reach={'horizon_minutes':steps*time_step/60000,'paths':paths,'method':'historical-block-bootstrap',
          'calibrated':False,'history_returns':len(returns),'sample_interval_minutes':time_step/60000,
          'note':'Conditional price reach scenario, not liquidation probability. Discrete sampling misses intrabar crossings; intervals quantify sampling error only'}
    targets=[]
    for side in range(2):
        layer=host_grid[side,-1];positive=layer[layer>0]
        if not len(positive):continue
        candidates=[i for i in range(1,B-1) if layer[i]>layer[i-1] and layer[i]>=layer[i+1]]
        selected=[]
        for i in sorted(candidates,key=lambda i:layer[i],reverse=True):
            if any(abs(i-j)<4 for j in selected):continue
            if (side==0 and centers[i]>=current) or (side==1 and centers[i]<=current):continue
            selected.append(i)
            if len(selected)>=16:break
        for i in selected:
            amount=float(layer[max(0,i-1):min(B,i+2)].sum())
            local_floor=max(float(layer[max(0,i-3)]),float(layer[min(B-1,i+3)]))
            prominence=max(0.,1-local_floor/max(layer[i],1e-30))
            if prominence<.02:continue
            prob=ci=None
            if reach:
                distance=math.log(centers[i]/current)
                prob=float(np.mean(lows<=distance) if side==0 else np.mean(highs>=distance))
                n=reach['paths'];z=1.96;den=1+z*z/n;mid=(prob+z*z/(2*n))/den
                half=z*math.sqrt(prob*(1-prob)/n+z*z/(4*n*n))/den;ci=[max(0,mid-half),min(1,mid+half)]
            targets.append({'price':float(centers[i]),'low':float(edges[max(0,i-1)]),
              'high':float(edges[min(B,i+2)]),'side':'long' if side==0 else 'short',
              'quote_notional':amount,'quality':float(host_confidence[-1,i]),'prominence':prominence,
              'active_hours':float(np.count_nonzero(host_grid[side,:,i]>layer[i]*.2)*time_step/3600000),
              'price_reach_probability':prob,'price_reach_interval':ci,
              'scenario_reachable_notional':amount*prob if prob is not None else None})
    targets.sort(key=lambda r:((r['scenario_reachable_notional'] if reach else r['quote_notional'])*r['prominence']*r['quality'],r['quote_notional']*r['prominence']*r['quality']),reverse=True)
    targets=targets[:16]
    zones=[{'price':t['price'],'long':t['quote_notional'] if t['side']=='long' else 0.,
      'short':t['quote_notional'] if t['side']=='short' else 0.,'confidence':t['quality']} for t in targets]
    # Walk-forward diagnostic: score prints only against the PRECEDING map snapshot.
    captured=observed=0.; tested=0
    for ev in events:
        ti=int(np.searchsorted(times,ev['timestamp'],side='left'))-1;pi=int((math.log(ev['price'])-loglo)/dlog)
        if ev['position_side']=='unknown' or ti<0 or ti>=T or not 0<=pi<B:continue
        layer=host_grid[0 if ev['position_side']=='long' else 1,ti];positive=layer[layer>0]
        if len(positive)==0:continue
        value=ev['quantity']*ev['price'];observed+=value;tested+=1
        if layer[max(0,pi-2):min(B,pi+3)].max()>=np.quantile(positive,.8):captured+=value
    candles=[]
    for ti,by_venue in sorted(candle_by_time.items()):
        points=[p for values in by_venue.values() for p in values]
        series=list(by_venue.values());weights=np.asarray([max(sum(p.volume for p in values),1e-20) for values in series]);prices=np.asarray([values[-1].price for values in series])
        candles.append({'timestamp':times[ti],'open':float(np.average([values[0].open or values[0].price for values in series],weights=weights)),
          'high':max(p.high for p in points),'low':min(p.low for p in points),'close':float(np.average(prices,weights=weights)),'volume':sum(p.volume for p in points)})
    total_oi=sum(t['oi_base'] or 0 for t in totals)
    quality_summary={'oi_coverage':sum(c['oi_rows'] for c in coverage)/max(1,sum(c['rows'] for c in coverage)),
      'identified_long_fraction':sum(t['identified_long_base'] for t in totals)/total_oi if total_oi else 0,
      'identified_short_fraction':sum(t['identified_short_base'] for t in totals)/total_oi if total_oi else 0,
      'stale_venues':[c['exchange'] for c in coverage if not c['last_oi_at'] or last-c['last_oi_at']>900000]}
    return {'release':'0.3','data_quality':quality_summary,'model':VERSION,'symbol':body.symbol,'computeBackend':'cuda-hybrid' if gpu else 'cpu-vectorized','computePrecision':'float64',
      'computeStages':{'cohorts':'cpu','field_smoothing_and_confidence':'cuda' if gpu else 'cpu','price_path_scenarios':'cuda' if gpu else 'cpu'},
      'generated_at':body.generated_at or int(time.time()*1000),'as_of':last,'computed_ms':round((time.perf_counter()-started)*1000,2),
      'current_price':current,'interval_ms':time_step,'timestamps':times,'price_edges':edges.tolist(),'shape':[T,B],
      'snapshot_semantics':'valid at column timestamp and forward, never backward','encoding':'base64-float32-le-time-major','tiles':{'long':encode(host_grid[0]),'short':encode(host_grid[1]),'confidence':encode(host_confidence),
        'real_long':encode(host_real[0]),'real_short':encode(host_real[1]),'real_unknown':encode(host_real[2]),'prior_long':encode(host_prior[0]),'prior_short':encode(host_prior[1])},
      'zones':zones,'targets':targets,'price_reach_scenarios':reach,'events':events,'estimated_semantics':'Inferred growth/turnover cohorts; unknown carry-in is isolated in prior tiles','candles':candles,'venues':coverage,'exposure':totals,'params':par.model_dump(),
      'diagnostics':{'walk_forward_prints':tested,'observed_quote_notional':observed,'zone_capture_notional_fraction':captured/observed if observed else None,
        'calibrated':False,'validation_state':'insufficient_prints' if tested<50 else 'uncalibrated_walk_forward','note':'Preceding-snapshot coverage at causal mark/trade proxies, not bankruptcy prices or predictive precision.'},
      'source_meta':body.meta,'warnings':['Estimated exposure, not actual user positions.',
        'Unknown leverage, cross-margin collateral and risk tiers are scenario assumptions.',
        'Carry-in entry prices and turnover are uncertain. Confidence is a data/model quality score, not a liquidation probability.',
        'Public liquidation prints may be sampled; absence does not prove zero liquidations.',
        'Linear perpetuals only; no spot, inverse contracts or mixed quote currencies.'],
      'omitted_venues':[v.exchange for v in body.venues if v not in usable]}
