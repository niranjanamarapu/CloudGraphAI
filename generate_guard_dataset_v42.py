"""CloudGraph AI V4.2: synthetic, unprotected fault and payload simulation."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np

SERVICES = ['Database','Cache','Storage','Application_Server','API_Gateway']
DEPENDENCIES = dict(zip(SERVICES, [['Application_Server']]*3 + [['API_Gateway'], []]))
DEFECTS = ['CORRUPTED_PAYLOAD','HIGH_LATENCY','REQUEST_OVERLOAD','SERVICE_FAILURE','STALE_DATA','RESOURCE_EXHAUSTION']
BASE = np.array([[40,650,65,2.5],[25,800,20,1.2],[35,500,80,2],[45,900,90,3],[30,1000,45,1.5]])
HORIZON = 4

def simulate(sid, hours, rng, pid):
    # Latent incidents, not derived from measured features.
    root = np.zeros((hours,5,6)); cascade = np.zeros_like(root)
    recovery = np.full((hours,5),-1,dtype=int)
    incidents=[]
    if rng.random()<.8:
        for _ in range(int(rng.choice([1,2,3],p=[.65,.28,.07]))):
            s=int(rng.integers(0,4)); start=int(rng.integers(5,hours-10)); end=min(hours,start+int(rng.integers(3,13)))
            ds=rng.choice(6,size=int(rng.choice([1,2,3],p=[.55,.35,.1])),replace=False)
            severity=float(rng.uniform(.25,1.5)); mode=str(rng.choice(['gradual','sudden','intermittent']))
            profile=np.ones(end-start)*severity
            if mode=='gradual': profile*=np.linspace(.2,1,len(profile))
            if mode=='intermittent': profile*=rng.choice([0.,1.],len(profile),p=[.25,.75]); profile[0]=severity
            for d in ds:
                root[start:end,s,d]=np.maximum(root[start:end,s,d],profile)
            incidents.append(dict(service=SERVICES[s],start=start,end=end,severity=severity,mode=mode,defects=[DEFECTS[d] for d in ds]))
    # Affected upstream services can trigger downstream incidents after a delay.
    # This is a probabilistic dependency simulator, not a measured causal model.
    # V4.2 - Condition-dependent fault propagation

    # Generate workload before propagation
    workload = np.ones(hours)
    drift = 0.0
    burst = 0.0

    for t in range(hours):
        drift = 0.8 * drift + rng.normal(0, 0.09)

        burst = 0.65 * burst + (
            rng.uniform(0.25, 1.0)
            if rng.random() < 0.08 else 0
        )

        workload[t] = max(
            0.4,
            1 + 0.22 * np.sin(2 * np.pi * t / 24)
            + drift + burst
        )

    # Dependency-specific sensitivity
    edge_strength = {
        0: 0.85,
        1: 0.65,
        2: 0.75,
        3: 0.90
    }

    # Defect-specific propagation sensitivity
    defect_sensitivity = np.array([
        0.85,
        0.75,
        0.80,
        0.95,
        0.70,
        0.80
    ])

    for s in range(4):

        dst = 3 if s < 3 else 4

        active = np.maximum(
            root[:, s],
            cascade[:, s]
        )

        for d in range(6):

            persistence = 0
            scheduled_until = -1

            for t in range(hours):

                strength = active[t, d]

                if strength <= 0:
                    persistence = 0
                    continue

                persistence += 1

                if t < scheduled_until:
                    continue

                # Current operational workload
                load = np.clip(
                    workload[t] / 2.0, 0, 1
                )

                severity = np.clip(
                    strength / 1.5, 0, 1
                )

                duration_factor = min(
                    persistence / 5.0, 1.0
                )

                dependency = edge_strength[s]

                # Combined propagation pressure
                pressure = (
                    0.35 * severity
                    + 0.25 * load
                    + 0.20 * duration_factor
                    + 0.20 * dependency
                )

                pressure *= defect_sensitivity[d]

                # Retain uncertainty
                pressure += rng.normal(0, 0.08)

                probability = float(
                    np.clip(
                        0.03 + 0.65 * pressure,
                        0.03,
                        0.80
                    )
                )

                if rng.random() >= probability:
                    continue

                # Higher pressure produces shorter delays
                delay = int(
                    np.clip(
                        round(
                            4 - 3 * pressure
                            + rng.normal(0, 0.65)
                        ),
                        1,
                        4
                    )
                )

                a = t + delay

                duration = int(
                    np.clip(
                        round(
                            2 + 3 * severity
                            + rng.normal(0, 1)
                        ),
                        2,
                        7
                    )
                )

                b = min(hours, a + duration)

                propagated_strength = (
                    strength
                    * dependency
                    * rng.uniform(0.65, 1.15)
                )

                cascade[a:b, dst, d] = np.maximum(
                    cascade[a:b, dst, d],
                    propagated_strength
                )

                scheduled_until = b
    active=np.maximum(root,cascade); flags=active>0
    for s in range(5):
        t=0
        while t<hours:
            if not flags[t,s].any(): t+=1; continue
            end=t+1
            while end<hours and flags[end,s].any(): end+=1
            recovery[t:end,s]=end if end<hours else -1
            t=end
    rows=[]; payloads=[]
    scale=rng.lognormal(0,.15,(5,3)); residual=np.zeros((5,6))
    for t in range(hours):
        for s,name in enumerate(SERVICES):
            cpu0,req0,lat0,cost0=BASE[s]; w=workload[t]
            residual[s]=.45*residual[s]+active[t,s]
            c,l,o,f,a,r=residual[s]
            cpu=np.clip(cpu0*scale[s,0]+22*(w-1)+12*o+23*r+rng.normal(0,9),0,100)
            req=int(max(0,req0*scale[s,1]*w*(1+.65*o)+rng.normal(0,140)))
            lat=max(1,lat0*scale[s,2]*(.7+.3*w)+55*l+45*f+25*r+rng.normal(0,24))
            err=np.clip(rng.beta(1.3,35)+.12*f+.045*c+.02*o,0,1)
            avail=int(rng.random()>min(.9,.008+.30*f))
            validity=np.clip(1-rng.beta(1.2,30)-.13*c,0,1)
            age=max(0,rng.gamma(1.5,.28)+.35*max(w-1,0)+1.7*a+rng.normal(0,.15))
            cost=max(0,cost0+.015*cpu+.0005*req+.001*lat+rng.normal(0,.12))
            row=dict(scenario_id=sid,hour=t,service=name,cpu_usage=round(float(cpu),3),requests=req,latency_ms=round(lat,3),error_rate=round(float(err),4),available=avail,payload_validity=round(float(validity),4),payload_age_hours=round(age,3),cost_usd=round(cost,4),anomaly=int(flags[t,s].any()),root_cause=int((root[t,s]>0).any()),defect_count=int(flags[t,s].sum()),cascade_fault=int((cascade[t,s]>0).any()),future_target_valid=int(t+HORIZON<hours))
            for d,defect in enumerate(DEFECTS):
                row['label_'+defect.lower()]=int(flags[t,s,d]); row['cascade_'+defect.lower()]=int(cascade[t,s,d]>0)
                future=np.flatnonzero(cascade[t+1:t+1+HORIZON,s,d]>0) if t+HORIZON<hours and not flags[t,s,d] else []
                row['future_cascade_'+defect.lower()]=int(len(future)>0) if t+HORIZON<hours else -1
                row['timing_'+defect.lower()]=int(future[0]+1) if len(future) else -1
            row['future_cascade_risk']=max(row['future_cascade_'+d.lower()] for d in DEFECTS)
            rows.append(row)
            for dst in DEPENDENCIES[name]:
                for _ in range(int(rng.integers(1,5))):
                    pid+=1; delay=int(rng.choice([1,2,3,4],p=[.65,.25,.08,.02])); arrival=t+delay
                    valid=int(rng.random()<validity); status=503 if not avail or rng.random()<err else 200
                    response=round(max(1,rng.normal(lat,max(5,lat*.1))),3); arrival_age=round(age+delay,3)
                    defects=[d for d,condition in zip([DEFECTS[0],DEFECTS[1],DEFECTS[3],DEFECTS[4]],[not valid,response>200,status>=500,arrival_age>3]) if condition]
                    rec=int(recovery[t,s]); post=int(rec>=0 and arrival>=rec and (arrival>=hours or not flags[arrival,s].any()))
                    payloads.append(dict(scenario_id=sid,payload_id=pid,source=name,destination=dst,sent_hour=t,arrival_hour=arrival,transmission_delay_hours=delay,payload_data=json.dumps({'id':pid,'value':float(rng.uniform(1,100)) if valid else 'INVALID'}),payload_valid=valid,response_time_ms=response,status_code=status,essential=int(rng.random()<.7),payload_age_at_arrival=arrival_age,source_cpu_usage=row['cpu_usage'],source_requests=req,source_fault_active=int(flags[t,s].any()),source_recovery_hour=rec,post_recovery_arrival=post,unsafe_payload=int(bool(defects)),payload_defects='|'.join(defects)))
    first=incidents[0] if incidents else None
    scenario=dict(scenario_id=sid,has_fault=int(bool(incidents)),root_service=first['service'] if first else 'None',fault_start=first['start'] if first else -1,recovery_hour=first['end'] if first else -1,severity=first['severity'] if first else 0,defect_types='|'.join(first['defects']) if first else '',incidents_json=json.dumps(incidents))
    return rows,payloads,scenario,pid

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scenarios',type=int,default=2000); p.add_argument('--hours',type=int,default=72); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',type=Path,default=Path('data/v42')); args=p.parse_args()
    if args.hours<24 or args.scenarios<1: p.error('Require at least 24 hours and one scenario')
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    names=['guard_service_metrics.csv','guard_payload_events.csv','guard_scenarios.csv']
    if any((out/n).exists() for n in names): raise SystemExit('Output already exists; choose a new --output folder.')
    rng=np.random.default_rng(args.seed); counts=Counter(); pid=0
    with (out/names[0]).open('w',newline='',encoding='utf-8') as f1,(out/names[1]).open('w',newline='',encoding='utf-8') as f2,(out/names[2]).open('w',newline='',encoding='utf-8') as f3:
        writers=None
        for sid in range(args.scenarios):
            rows,payloads,scenario,pid=simulate(sid,args.hours,rng,pid)
            assert len(rows)==args.hours*5 and len({(r['hour'],r['service']) for r in rows})==len(rows)
            for r in rows:
                assert r['defect_count']==sum(r['label_'+d.lower()] for d in DEFECTS)
                assert 0<=r['cpu_usage']<=100 and 0<=r['error_rate']<=1
                counts['service observations']+=1; counts['cascade observations']+=r['cascade_fault']; counts['future positive observations']+=int(r['future_cascade_risk']==1)
                for d in DEFECTS: counts[d]+=r['label_'+d.lower()]
            for q in payloads:
                assert q['arrival_hour']>q['sent_hour']; assert ('STALE_DATA' in q['payload_defects'])==(q['payload_age_at_arrival']>3)
                counts['payloads']+=1; counts['unsafe payloads']+=q['unsafe_payload']; counts['post-recovery unsafe payloads']+=q['unsafe_payload']*q['post_recovery_arrival']
            if writers is None:
                writers=[csv.DictWriter(f,fieldnames=list(sample)) for f,sample in zip([f1,f2,f3],[rows[0],payloads[0],scenario])]
                for writer in writers: writer.writeheader()
            writers[0].writerows(rows); writers[1].writerows(payloads); writers[2].writerow(scenario)
            if (sid+1)%50==0 or sid+1==args.scenarios: print(f'Generated {sid+1}/{args.scenarios}',flush=True)
    assert counts['service observations']==args.scenarios*args.hours*5
    summary=dict(seed=args.seed,scenarios=args.scenarios,hours=args.hours,horizon=HORIZON,counts=dict(counts))
    (out/'generation_summary.json').write_text(json.dumps(summary,indent=2))
    print('\nCLOUDGRAPH AI V4.2 - DATASET SUMMARY'); print(json.dumps(summary,indent=2)); print('DATA VALIDATION: PASSED'); print('Files saved in:',out)

if __name__=='__main__': main()


