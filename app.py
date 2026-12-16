import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
from time import perf_counter

st.set_page_config(page_title="Assembly Line Balancing Laboratory", page_icon="🏭", layout="wide")
st.title("🏭 Assembly Line Balancing Laboratory")
st.caption("Precedence-constrained workstation design, heuristics, optimization and production-line analytics.")

SAMPLE = pd.DataFrame({
 "task":["A","B","C","D","E","F","G","H","I","J","K","L"],
 "description":["Prepare base","Fit component 1","Fit component 2","Wire unit","Install cover","Test circuit","Label product","Final inspection","Pack item","Attach seal","Record serial","Dispatch"],
 "time":[4,6,5,7,4,8,3,6,5,2,3,4],
 "predecessors":["","A","A","B;C","D","D","E;F","G","H","I","J","K"]})

def preds(v):
    return [] if pd.isna(v) or not str(v).strip() else [x.strip() for x in str(v).replace(",",";").split(";") if x.strip()]

def validate(df):
    d=df.copy(); d.columns=[str(c).strip().lower() for c in d.columns]
    if not {"task","time","predecessors"}.issubset(d.columns): return None,["Required columns: task, time, predecessors."]
    d=d[["task","time","predecessors"]].copy()
    d["task"]=d.task.astype(str).str.strip(); d["time"]=pd.to_numeric(d.time,errors="coerce")
    d["predecessors"]=d.predecessors.fillna("").astype(str)
    e=[]
    if d.empty: e.append("No tasks supplied.")
    if d.task.eq("").any() or d.task.duplicated().any(): e.append("Task IDs must be nonblank and unique.")
    if d.time.isna().any() or (d.time<=0).any(): e.append("Task times must be positive numeric values.")
    ids=set(d.task)
    for _,r in d.iterrows():
        for p in preds(r.predecessors):
            if p not in ids: e.append(f"Unknown predecessor {p} for task {r.task}.")
            if p==r.task: e.append(f"Task {r.task} cannot precede itself.")
    if not e:
        g=nx.DiGraph(); g.add_nodes_from(d.task)
        for _,r in d.iterrows():
            for p in preds(r.predecessors): g.add_edge(p,r.task)
        if not nx.is_directed_acyclic_graph(g): e.append("Precedence graph contains a cycle.")
    return (None,e) if e else (d,[])

def graph_of(d):
    g=nx.DiGraph(); g.add_nodes_from(d.task)
    for _,r in d.iterrows():
        for p in preds(r.predecessors): g.add_edge(p,r.task)
    return g

def cross(o,a,b): return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])

def priorities(d,g,rule):
    t=dict(zip(d.task,d.time)); desc={x:nx.descendants(g,x) for x in g}
    if rule=="Ranked Positional Weight": return {x:t[x]+sum(t[y] for y in desc[x]) for x in t}
    if rule=="Most followers": return {x:len(desc[x]) for x in t}
    if rule=="Shortest task time": return {x:-t[x] for x in t}
    return t.copy()

def heuristic(d,ct,rule):
    g=graph_of(d); times=dict(zip(d.task,d.time)); pr=priorities(d,g,rule)
    rem=set(times); done=set(); stations=[]
    while rem:
        station=[]; load=0.0
        while True:
            eligible=[x for x in rem if set(g.predecessors(x)).issubset(done.union(station))]
            fit=[x for x in eligible if load+times[x]<=ct+1e-9]
            if not fit: break
            x=sorted(fit,key=lambda x:(-pr[x],x))[0]
            station.append(x); load+=times[x]; rem.remove(x)
        if not station:
            too=[x for x in rem if times[x]>ct+1e-9]
            if too: raise ValueError("Cycle time is below task time for: "+", ".join(too))
            raise ValueError("No eligible task fits; review cycle time and precedence.")
        stations.append(station); done.update(station)
    return stations

def solve_mip(d, mode, ct, k, limit):
    """
    Solve the basic SALBP-1 or SALBP-2 mixed-integer model.
    Decision variables are created individually for compatibility across
    PuLP releases and installations.
    """
    try:
        import pulp
    except Exception as exc:
        return None, f"PuLP could not be imported: {exc}. Install the pinned requirements."

    tasks = list(d.task)
    n = len(tasks)
    tm = dict(zip(d.task, d.time))
    g = graph_of(d)

    try:
        if mode == "SALBP-1: minimize stations":
            if ct < max(tm.values()):
                return None, "Cycle time is below the longest task."

            S = n
            prob = pulp.LpProblem("SALBP1", pulp.LpMinimize)

            # Explicit variable construction avoids reliance on LpVariable.dicts().
            x = {
                t: {
                    s: pulp.LpVariable(f"x_{i}_{s}", cat=pulp.LpBinary)
                    for s in range(S)
                }
                for i, t in enumerate(tasks)
            }
            y = {
                s: pulp.LpVariable(f"y_{s}", cat=pulp.LpBinary)
                for s in range(S)
            }

            prob += pulp.lpSum(y[s] for s in range(S))

            for t in tasks:
                prob += pulp.lpSum(x[t][s] for s in range(S)) == 1

            for s in range(S):
                prob += pulp.lpSum(tm[t] * x[t][s] for t in tasks) <= ct * y[s]
                for t in tasks:
                    prob += x[t][s] <= y[s]
                if s < S - 1:
                    prob += y[s] >= y[s + 1]

            for u, v in g.edges:
                prob += (
                    pulp.lpSum(s * x[u][s] for s in range(S))
                    <= pulp.lpSum(s * x[v][s] for s in range(S))
                )
            C = float(ct)

        else:
            S = int(k)
            if S < 1:
                return None, "The number of stations must be at least one."

            prob = pulp.LpProblem("SALBP2", pulp.LpMinimize)
            x = {
                t: {
                    s: pulp.LpVariable(f"x_{i}_{s}", cat=pulp.LpBinary)
                    for s in range(S)
                }
                for i, t in enumerate(tasks)
            }
            C = pulp.LpVariable(
                "cycle_time",
                lowBound=max(tm.values()),
                cat=pulp.LpContinuous
            )

            prob += C

            for t in tasks:
                prob += pulp.lpSum(x[t][s] for s in range(S)) == 1

            for s in range(S):
                prob += pulp.lpSum(tm[t] * x[t][s] for t in tasks) <= C

            for u, v in g.edges:
                prob += (
                    pulp.lpSum(s * x[u][s] for s in range(S))
                    <= pulp.lpSum(s * x[v][s] for s in range(S))
                )

        start_time = perf_counter()

        # PuLP 2.9.0 provides PULP_CBC_CMD. Catch missing-solver errors clearly.
        solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=int(limit))
        status_code = prob.solve(solver)

        elapsed = perf_counter() - start_time
        status_label = pulp.LpStatus.get(status_code, str(status_code))

        if status_label not in ("Optimal", "Feasible"):
            return None, f"Solver status: {status_label}. Check solver availability and model feasibility."

        groups = []
        for s in range(S):
            group = [
                t for t in tasks
                if pulp.value(x[t][s]) is not None and pulp.value(x[t][s]) > 0.5
            ]
            if group:
                groups.append(group)

        if mode != "SALBP-1: minimize stations":
            C_value = pulp.value(C)
            if C_value is None:
                return None, "The solver did not return a cycle-time value."
            C_value = float(C_value)
        else:
            C_value = float(C)

        return {
            "stations": groups,
            "cycle_time": C_value,
            "status": status_label,
            "runtime": elapsed
        }, None

    except Exception as exc:
        return None, (
            "The optimization solver could not complete the model. "
            f"Details: {type(exc).__name__}: {exc}. "
            "The heuristic solution remains available; check the PuLP installation."
        )

def calc(stations,d,ct):
    tm=dict(zip(d.task,d.time)); loads=[sum(tm[t] for t in ss) for ss in stations]
    work=sum(tm.values()); available=len(stations)*ct
    return {"loads":loads,"idle":[ct-v for v in loads],"work":work,"stations":len(stations),
            "eff":100*work/available,"delay":100-100*work/available,
            "idle_total":available-work,"smooth":float(np.sqrt(sum((max(loads)-v)**2 for v in loads))),
            "lower":int(np.ceil(work/ct-1e-10))}

def assignment(stations,d):
    tm=dict(zip(d.task,d.time))
    return pd.DataFrame([{"Station":i+1,"Task":t,"Task time":tm[t]} for i,ss in enumerate(stations) for t in ss])

st.sidebar.header("1. Task data")
source=st.sidebar.radio("Input",["Built-in example","Edit task table","Upload CSV"])
if source=="Built-in example": raw=SAMPLE.copy()
elif source=="Edit task table": raw=st.sidebar.data_editor(SAMPLE,num_rows="dynamic",use_container_width=True)
else:
    f=st.sidebar.file_uploader("CSV: task,time,predecessors",type="csv")
    raw=pd.read_csv(f) if f else SAMPLE.copy()
d,errs=validate(raw)
if errs:
    for e in errs: st.error(e)
    st.stop()

g=graph_of(d); total=float(d.time.sum()); max_task=float(d.time.max())
st.sidebar.header("2. Balancing objective")
mode=st.sidebar.selectbox("Problem type",["SALBP-1: minimize stations","SALBP-2: minimize cycle time"])
ct=float(st.sidebar.number_input("Target cycle time",min_value=max_task,value=float(max(max_task,total/4)),step=1.0)) if mode.startswith("SALBP-1") else max_task
k=int(st.sidebar.number_input("Number of stations",min_value=1,max_value=len(d),value=min(4,len(d)))) if mode.startswith("SALBP-2") else min(4,len(d))
rule=st.sidebar.selectbox("Priority rule",["Ranked Positional Weight","Largest Candidate","Most followers","Shortest task time"])
use_mip=st.sidebar.checkbox("Run mixed-integer optimization (PuLP/CBC)",True)
limit=st.sidebar.slider("Solver time limit (seconds)",5,120,20) if use_mip else 20

st.subheader("1. Task data and precedence network")
a,b=st.columns([1.1,1])
with a: st.dataframe(d,use_container_width=True,hide_index=True)
with b:
    try: pos=nx.nx_agraph.graphviz_layout(g,prog="dot")
    except Exception: pos=nx.spring_layout(g,seed=11)
    ex=[]; ey=[]
    for u,v in g.edges: ex += [pos[u][0],pos[v][0],None]; ey += [pos[u][1],pos[v][1],None]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=ex,y=ey,mode="lines",line=dict(color="#999"),hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[pos[x][0] for x in g],y=[pos[x][1] for x in g],mode="markers+text",
      text=[f"{x}<br>{dict(zip(d.task,d.time))[x]:g}" for x in g],textposition="middle center",
      marker=dict(size=38,color="#4C78A8"),hovertext=[f"{x}: {dict(zip(d.task,d.time))[x]}" for x in g],hoverinfo="text"))
    fig.update_layout(height=420,showlegend=False,template="plotly_white",xaxis_visible=False,yaxis_visible=False,margin=dict(l=5,r=5,t=5,b=5))
    st.plotly_chart(fig,use_container_width=True)
st.caption("Arrow A → B means A must be completed before B. Task duration is shown with each node.")

st.subheader("2. Construct a workstation balance")
try:
    if mode.startswith("SALBP-1"):
        hstations=heuristic(d,ct,rule); hct=ct
    else:
        lo=max_task; hi=total; best=None
        for _ in range(42):
            mid=(lo+hi)/2
            try:
                candidate=heuristic(d,mid,rule)
                if len(candidate)<=k: best=candidate; hi=mid
                else: lo=mid
            except ValueError: lo=mid
        hstations=best if best else heuristic(d,total,rule)
        hct=max(sum(dict(zip(d.task,d.time))[t] for t in ss) for ss in hstations)
except Exception as e: st.error(str(e)); st.stop()

chosen=hstations; chosen_ct=hct; mip=None
if use_mip:
    mip,err=solve_mip(d,mode,ct,k,limit)
    if mip:
        chosen=mip["stations"]; chosen_ct=mip["cycle_time"]
        st.success(f"Solver: {mip['status']} · {mip['runtime']:.3f} seconds")
    elif err: st.warning(err)

m=calc(chosen,d,chosen_ct); ass=assignment(chosen,d)
station_of={t:i for i,ss in enumerate(chosen) for t in ss}
valid=all(station_of[p]<=station_of[r.task] for _,r in d.iterrows() for p in preds(r.predecessors))
if valid: st.success("Precedence constraints satisfied.")
else: st.error("Precedence validation failed.")

cols=st.columns(6)
for col,label,value in zip(cols,["Stations","Cycle time","Total work","Efficiency","Balance delay","Smoothness"],
 [m["stations"],f"{chosen_ct:.2f}",f'{m["work"]:.1f}',f'{m["eff"]:.1f}%',f'{m["delay"]:.1f}%',f'{m["smooth"]:.2f}']):
    col.metric(label,value)

loads=pd.DataFrame({"Station":[f"S{i}" for i in range(1,len(chosen)+1)],"Work content":m["loads"],"Idle time":m["idle"],
 "Utilization (%)":[100*x/chosen_ct for x in m["loads"]]})
t1,t2,t3,t4,t5,t6=st.tabs(["Balance visualizations","Station assignments","Performance dashboard","What-if analysis","Methods and optimization","Export and exercises"])
with t1:
    st.subheader("Workstation task loading")
    fig=go.Figure()
    colors=px.colors.qualitative.Set3
    for i,ss in enumerate(chosen):
        base=0
        for j,t in enumerate(ss):
            fig.add_trace(go.Bar(x=[f"Station {i+1}"],y=[dict(zip(d.task,d.time))[t]],base=[base],name=t,
              marker_color=colors[(i+j)%len(colors)],text=f"{t} · {dict(zip(d.task,d.time))[t]:g}",textposition="inside"))
            base+=dict(zip(d.task,d.time))[t]
    fig.add_hline(y=chosen_ct,line_dash="dash",line_color="red",annotation_text=f"Cycle time {chosen_ct:.2f}")
    fig.update_layout(barmode="overlay",height=500,yaxis_title="Time units",template="plotly_white")
    st.plotly_chart(fig,use_container_width=True)
    fig2=go.Figure()
    fig2.add_bar(x=loads.Station,y=loads["Work content"],name="Work content")
    fig2.add_bar(x=loads.Station,y=loads["Idle time"],name="Idle time")
    fig2.update_layout(barmode="stack",height=370,yaxis_title="Time units",template="plotly_white")
    st.plotly_chart(fig2,use_container_width=True)
with t2:
    for i,ss in enumerate(chosen,1):
        with st.expander(f"Station {i} · {m['loads'][i-1]:.2f} time units",expanded=True):
            st.write(" → ".join(ss)); st.progress(min(1,m["loads"][i-1]/chosen_ct))
            st.dataframe(ass[ass.Station==i],use_container_width=True,hide_index=True)
    st.dataframe(loads,use_container_width=True,hide_index=True)
with t3:
    c1,c2=st.columns(2)
    c1.plotly_chart(px.bar(loads,x="Station",y="Work content",title="Workload by station"),use_container_width=True)
    c2.plotly_chart(px.bar(loads,x="Station",y="Idle time",title="Idle time by station"),use_container_width=True)
    st.plotly_chart(px.pie(values=[m["work"],m["idle_total"]],names=["Productive work","Idle capacity"],hole=.4,title="Productive vs idle capacity"),use_container_width=True)
    st.plotly_chart(px.box(ass,x="Station",y="Task time",points="all",title="Task-time distribution by station"),use_container_width=True)
    st.metric("Theoretical lower bound on stations",m["lower"])
    st.caption("Lower bound = ceiling(total work / cycle time); precedence and indivisible tasks can require more stations.")
with t4:
    st.subheader("Cycle-time / station-count sensitivity")
    rows=[]
    if mode.startswith("SALBP-1"):
        candidates=sorted(set([max_task,ct,total/2,total/3,total/4,total]))
        for c in candidates:
            if c<max_task: continue
            try:
                ss=heuristic(d,c,rule); mm=calc(ss,d,c)
                rows.append({"Cycle time":c,"Stations":len(ss),"Efficiency (%)":mm["eff"],"Balance delay (%)":mm["delay"],"Smoothness":mm["smooth"]})
            except: pass
        sens=pd.DataFrame(rows)
        st.dataframe(sens,use_container_width=True,hide_index=True)
        if not sens.empty:
            st.plotly_chart(px.line(sens,x="Cycle time",y="Stations",markers=True),use_container_width=True)
            st.plotly_chart(px.line(sens,x="Cycle time",y="Efficiency (%)",markers=True),use_container_width=True)
    else:
        for stations in range(1,len(d)+1):
            lo=max_task; hi=total; best=None
            for _ in range(32):
                mid=(lo+hi)/2
                try:
                    ss=heuristic(d,mid,rule)
                    if len(ss)<=stations: best=ss; hi=mid
                    else: lo=mid
                except: lo=mid
            if best:
                cyc=max(sum(dict(zip(d.task,d.time))[t] for t in ss) for ss in best)
                rows.append({"Station limit":stations,"Estimated cycle time":cyc,"Efficiency (%)":100*total/(stations*cyc)})
        sens=pd.DataFrame(rows); st.dataframe(sens,use_container_width=True,hide_index=True)
        if not sens.empty: st.plotly_chart(px.line(sens,x="Station limit",y="Estimated cycle time",markers=True),use_container_width=True)
    st.info("Sensitivity experiments use the selected heuristic and are not guaranteed global optima.")
with t5:
    st.markdown("**SALBP-1:** minimize the number of stations for a specified cycle time.")
    st.latex(r"\\min \\sum_s y_s")
    st.markdown("**SALBP-2:** minimize cycle time for a fixed number of stations.")
    st.latex(r"\\min C")
    st.markdown("""**Heuristic priority rules**
- Ranked Positional Weight: task time plus all transitive successor times.
- Largest Candidate: prioritize longer tasks.
- Most Followers: prioritize tasks with more downstream successors.
- Shortest Task Time: prioritize shorter eligible tasks.

Heuristics quickly construct feasible balances but do not prove optimality. The optional mixed-integer model can prove optimality if the solver returns `Optimal`; `Feasible` does not establish a global optimum.""")
    st.write(f"Selected method: {rule}.")
    if mip: st.write(f"Optimization status: {mip['status']} · solve time {mip['runtime']:.3f}s.")
with t6:
    summary=pd.DataFrame([{"problem":mode,"priority_rule":rule,"tasks":len(d),"stations":m["stations"],"cycle_time":chosen_ct,
      "total_work":m["work"],"efficiency_percent":m["eff"],"balance_delay_percent":m["delay"],
      "idle_time":m["idle_total"],"smoothness_index":m["smooth"],"solver_status":mip["status"] if mip else "Heuristic"}])
    for label,frame,name in [("Task data",d,"assembly_tasks.csv"),("Assignments",ass,"station_assignments.csv"),("Station metrics",loads,"station_metrics.csv"),("Summary",summary,"assembly_line_summary.csv")]:
        st.download_button(f"Download {label} CSV",frame.to_csv(index=False).encode(),name,"text/csv")
    st.markdown("""**Suggested exercises**
1. Compare all four priority rules on the same precedence network.
2. Tighten cycle time in SALBP-1 and observe the workstation count.
3. Fix different station counts in SALBP-2 and compare achievable cycle times.
4. Add precedence links and examine the effect on feasible assignments.
5. Compare heuristic results with the mixed-integer solver.

**Assumptions and limitations:** deterministic task times; serial paced line; one product model; indivisible tasks; station-level precedence. The basic model excludes worker skills, ergonomics, equipment constraints, parallel stations, zoning, stochastic times, downtime, buffers, and rework. Validate all assumptions before industrial deployment.""")
st.divider()
st.caption("Assembly Line Balancing Laboratory · Educational decision-support application.")
