from pathlib import Path
import time
from datetime import datetime, timezone
import json
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_validate

st.set_page_config(page_title="Motorlab · Price studio", layout="wide",page_icon="🚙")
ROOT = Path(__file__).parent
FILES = {"CatBoost":"car_price_pipeline", "Random Forest":"Forest", "Ridge":"Ridge"}
CV = {"CatBoost":(1488.9441,2141.5056,.9185,.0292),
      "Random Forest":(1565.4775,2266.8681,.9096,.0194),
      "Ridge":(1752.9895,2541.227,.8845,.035)}
TEAL="#087663"
INK="#132d38"
@st.cache_resource
def load(name):
    return joblib.load(ROOT / "artifacts" / (FILES[name]+".joblib"))

@st.cache_data
def data(part):
    d=pd.read_csv(ROOT / (part+".csv"))
    return d.drop(columns="price"),d.price

X,y=data("train")
test,truth=data("test")
s=st.session_state
s.setdefault("history",[])
s.setdefault("mode",{})
s.setdefault("revision",0)
s.setdefault("car",12)
s.setdefault("version",0)

def metrics(items):
    for col,(k,v) in zip(st.columns(len(items)),items):
        with col.container(border=True):
            st.metric(k,v)

def score(actual,pred):
    e=np.asarray(actual)-np.asarray(pred)
    total=((actual-actual.mean())**2).sum()
    return [np.abs(e).mean(),np.sqrt(np.mean(e**2)),1-(e**2).sum()/total if total else np.nan]

def scatter(df,x,y,diagonal=False):
    dots=alt.Chart(df).mark_circle(size=78,color=TEAL,opacity=.78).encode(
        x=alt.X(x+':Q',scale=alt.Scale(zero=False)),y=alt.Y(y+':Q',scale=alt.Scale(zero=False)),
        tooltip=list(df.columns))
    if diagonal:
        ends=[df[[x,y]].min().min(),df[[x,y]].max().max()]
        line=alt.Chart(pd.DataFrame({x:ends,y:ends})).mark_line(color="#c4743d",strokeDash=[5,4]).encode(x=x+':Q',y=y+':Q')
    else:
        line=alt.Chart(pd.DataFrame({"zero":[0]})).mark_rule(color="#c4743d").encode(y="zero:Q")
    st.altair_chart((line+dots).properties(height=265),use_container_width=True)

def best():
    s.mode.pop(name,None)
    s.revision+=1

with st.sidebar:
    st.markdown("## MOTORLAB")
    st.caption("CAR PRICE STUDIO  /  TARUN MAHOR")
    page=st.radio("Workspace",["Estimate","Model lab","Performance","Monitor","About"])
    st.divider()
    name=st.selectbox("Model",list(FILES))
    custom=name in s.mode
    st.caption("Custom settings active" if custom else "Best settings active")
    st.button("Restore best parameters",on_click=best,use_container_width=True)
    st.caption("164 training cars   ·   41 test cars")
base=load(name)
active,config,cv=s.mode.get(name,(base,{},CV[name]))
run=name+(" · Custom" if custom else " · Best")
st.caption("MOTORLAB    /    "+run.upper())
labels = dict(symboling="Insurance risk rating", door_number="Doors",
              cylinder_number="Cylinders", drive_wheel="Drivetrain",
              peak_rpm="Peak RPM", city_mpg="City MPG", highway_mpg="Highway MPG")
groups = {
    "01   Vehicle": "brand car_body door_number drive_wheel engine_location symboling",
    "02   Engine": "engine_type cylinder_number engine_size horsepower peak_rpm aspiration bore_ratio stroke compression_ratio",
    "03   Dimensions and weight": "wheelbase car_length car_width car_height curb_weight",
    "04   Fuel and economy": "fuel_type fuel_system city_mpg highway_mpg"
}
if page=="Estimate":
    st.title("Estimate a car’s price")
    st.write("Start with a real specification or edit any field. Estimates use the original dataset’s price units.")
    presets={f"{X.brand[i].title()} · {X.car_body[i]} · {X.horsepower[i]} hp":i for i in [12,0,int(X.index[X.brand=="bmw"][0])]}
    a,b=st.columns([3,1])
    pick=a.selectbox("Example vehicle",list(presets))
    if b.button("Load example"):
        s.car=presets[pick]
        s.version+=1
        s.pop("current",None)
        s.pop("last",None)
    result=st.container()
    with st.form("specs"):
        row={}
        for title,fields in groups.items():
            st.subheader(title)
            cols=st.columns(3)
            for i,k in enumerate(fields.split()):
                label=labels.get(k,k.replace("_"," ").capitalize())
                v=s.get("current",X.loc[s.car].to_dict())[k]
                col=cols[i%3]
                key=f"{s.version}_{k}"
                if X[k].dtype=="object" or k in ("cylinder_number","door_number","symboling"):
                    opts=sorted(X[k].unique().tolist())
                    row[k]=col.selectbox(label,opts,index=opts.index(v),key=key)
                else:
                    integer=X[k].dtype.kind in "iu"
                    row[k]=col.number_input(label,value=int(v) if integer else float(v),
                        step=1 if integer else .01,key=key,
                        help=f"Training range {X[k].min()} to {X[k].max()}")
        submit=st.form_submit_button("Estimate price",type="primary",use_container_width=True)
    if submit:
        s.pop("last",None)
        s.current=row
        numeric=[k for k in X.select_dtypes("number") if k!="symboling"]
        outside=[k for k in numeric if not X[k].min()<=row[k]<=X[k].max()]
        if any(row[k]<=0 or not np.isfinite(row[k]) for k in numeric):
            result.error("Measurements must be finite and positive.")
        else:
            frame=pd.DataFrame([row])[X.columns]
            start=time.perf_counter()
            price=float(active.predict(frame)[0])
            ms=(time.perf_counter()-start)*1000
            if np.isfinite(price) and price>0:
                alternatives={n:float(load(n).predict(frame)[0]) for n in FILES}
                event={"ID":len(s.history)+1,"Time UTC":datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "Model":run,"Parameters":json.dumps(config,sort_keys=True) if custom else "Best",
                       "Prediction":price,"Actual":None,"Latency ms":round(ms,2),"Outside range":", ".join(outside),**row}
                s.history.append(event)
                s.last=(event,alternatives)
            else:
                result.error("No valid positive estimate for this combination. Check the vehicle inputs.")
    if "last" in s:
        e,alts=s.last
        with result.container(border=True):
            st.caption("LAST SUBMITTED VEHICLE   /   "+e["Model"])
            st.title(f"{e['Prediction']:,.2f}")
            st.write(f"{e['brand'].title()} · {e['car_body']} · {e['horsepower']} hp · {e['drive_wheel'].upper()}")
            if e["Outside range"]:
                st.warning("Outside the observed training range — "+e["Outside range"])
            st.caption("Same car with each model’s best settings")
            metrics([(n,f"{v:,.2f}") for n,v in alts.items()])
            st.caption("Submit again to apply changes. Add the recorded price under Monitor.")
elif page=="Model lab":
    st.title("Experiment with parameters")
    st.write("Change settings and run five-fold validation on the 164 training cars. The saved models stay unchanged.")
    grid={
        "CatBoost":{
        "iterations":([100,200,300,500],"Number of boosting rounds."),
        "learning_rate":([.01,.03,.05,.1,.15],"Contribution of each new tree."),
        "depth":([2,3,4,5,6],"Higher values allow more interactions."),
        "l2_leaf_reg":([1,3,5,10,15],"Larger values shrink leaf estimates."),
        "random_strength":([0,.5,1,2,5],"Noise added when choosing splits."),
        "bagging_temperature":([0,.5,1,2],"Higher values vary Bayesian sample weights more.")},
        "Random Forest":{
        "n_estimators":([100,200,300,500],"Number of trees averaged."),
        "max_depth":([None,3,5,7,10,15],"None allows unrestricted depth."),
        "min_samples_split":([2,4,6,8,10],"Minimum examples needed to split."),
        "min_samples_leaf":([1,2,3,4,5],"Larger leaves smooth predictions."),
        "max_features":(["sqrt","log2",.5,.8,1.0],"Feature subset considered at each split."),
        "bootstrap":([True,False],"True samples training rows with replacement.")},
        "Ridge":{"alpha":([.001,.01,.1,.3981071705534973,1.,10.,100.,1000.],"Larger values shrink coefficients more.")}}
    tuned=base[-1].get_params()
    with st.form("settings"):
        cols=st.columns(2)
        params={}
        for i,(k,(vals,hint)) in enumerate(grid[name].items()):
            c=cols[i%2]
            params[k]=c.selectbox(k,vals,index=vals.index(config.get(k,tuned[k])),
                format_func=lambda v:"Unlimited" if v is None else str(v),key=f"{name}{s.revision}{k}")
            c.caption(hint+" Best setting → "+str(tuned[k]))
        fit=st.form_submit_button("Train & apply custom settings",type="primary")
    if fit:
        with st.spinner("Evaluating five folds and fitting a session copy…"):
            model=clone(base).set_params(**{"model__"+k:v for k,v in params.items()})
            scores=cross_validate(model,X,y,cv=KFold(5,shuffle=True,random_state=42),
                scoring=["neg_mean_absolute_error","neg_root_mean_squared_error","r2"],error_score="raise",n_jobs=1)
            stats=(-scores["test_neg_mean_absolute_error"].mean(),-scores["test_neg_root_mean_squared_error"].mean(),
                   scores["test_r2"].mean(),scores["test_r2"].std())
            s.mode[name]=(model.fit(X,y),params,stats)
        st.rerun()
    st.subheader("Cross-validation results")
    st.dataframe(pd.DataFrame([CV[name],cv],columns=["MAE","RMSE","R²","R² SD"],index=["Best preset","Active model"]),use_container_width=True)
    st.caption("Lower MAE and RMSE are better. Repeated experiments on the same folds may overstate future performance.")
elif page=="Performance":
    st.title("Model performance")
    st.write("Fixed presets only · custom experiments appear in Model lab.")
    st.subheader("Five-fold validation")
    st.dataframe(pd.DataFrame.from_dict(CV,orient="index",columns=["MAE","RMSE","R²","R² SD"]),use_container_width=True)
    st.subheader(name+"   /   41 held-out cars")
    pred=base.predict(test)
    mae,rmse,r2=score(truth,pred)
    metrics([("MAE",f"{mae:,.2f}"),("RMSE",f"{rmse:,.2f}"),("R²",f"{r2:.4f}"),
              ("Within 20%",f"{(abs(truth-pred)<=truth*.2).mean():.1%}")])
    df=pd.DataFrame({"Actual":truth,"Estimate":pred,"Residual":truth-pred,"Brand":test.brand})
    left,right=st.columns(2)
    with left:
        st.write("**Actual vs estimated price**")
        scatter(df,"Actual","Estimate",True)
    with right:
        st.write("**Residuals by estimate**")
        scatter(df,"Estimate","Residual")
    st.caption("Positive residuals indicate underpricing. These 41 cars are a small retrospective benchmark.")
    with st.expander("Inspect errors"):
        st.dataframe(df.assign(Absolute_error=abs(truth-pred)).sort_values("Absolute_error",ascending=False))
    st.subheader("CatBoost · feature importance")
    cat=load("CatBoost")
    imp=pd.DataFrame({"Feature":cat[0].get_feature_names_out(),"Share":cat[-1].get_feature_importance()}).nlargest(10,"Share")
    st.altair_chart(alt.Chart(imp).mark_bar(color=TEAL).encode(x=alt.X("Share:Q",title="Importance (%)"),y=alt.Y("Feature:N",sort="-x"),tooltip=["Feature","Share"]),use_container_width=True)
elif page=="Monitor":
    st.title("Prediction monitor")
    st.write("This browser session only. Export before reloading or disconnecting. Actual prices are optional.")
    if not s.history:
        st.info("Submit a vehicle under Estimate to start monitoring.")
    else:
        with st.form("feedback"):
            records={f"#{e['ID']} · {e['brand']} · {e['Model']} · {e['Prediction']:,.2f}": e["ID"] for e in reversed(s.history)}
            ident=records[st.selectbox("Prediction ID",list(records))]
            actual=st.number_input("Recorded price",value=None,min_value=.01)
            if st.form_submit_button("Save actual price") and actual:
                s.history[ident-1]["Actual"]=actual
        log=pd.DataFrame(s.history)
        log["Actual"]=pd.to_numeric(log.Actual)
        log["Absolute error"]=(log.Actual-log.Prediction).abs()
        log["Run"]=log.Model+" / "+log.Parameters
        which=st.selectbox("Monitor scope",["All runs"]+log.Run.unique().tolist())
        d=log if which=="All runs" else log[log.Run==which]
        known=d.dropna(subset=["Actual"])
        metrics([("Predictions",len(d)),("Median latency",f"{d['Latency ms'].median():.1f} ms"),
            ("Range alerts",int(d['Outside range'].ne('').sum())),("Labeled",len(known))])
        if len(known):
            mae,rmse,_=score(known.Actual,known.Prediction)
            metrics([("Observed MAE",f"{mae:,.2f}"),("Observed RMSE",f"{rmse:,.2f}")])
        else:
            st.info("Add actual prices to calculate observed MAE and RMSE.")
        st.line_chart(d.set_index("ID")[["Prediction","Actual"]],height=240)
        st.dataframe(d.drop(columns="Run").iloc[::-1],hide_index=True,use_container_width=True)
        st.download_button("Export filtered history",d.to_csv(index=False),"predictions.csv","text/csv")
        if st.checkbox("Allow clearing all session history") and st.button("Clear history"):
            s.history=[]
            s.pop("last",None)
            st.rerun()
else:
    st.title("About this project")
    st.write("Tarun Mahor · Car price regression · 205 vehicles")
    st.write("24 inputs become 64 model features through standardization and one-hot encoding. CatBoost uses the original fitted pipeline. Ridge and Random Forest were reconstructed using the original split and validated against notebook scores.")
    st.write("Use the dataset’s original units. Insurance risk runs from −2 to 3. Dropdowns provide cleaned categories. Numeric ranges are training observations, not universal engineering limits.")
    st.write("The monitor measures prediction calls, input ranges and user-supplied errors. It cannot infer accuracy without actuals or establish population drift from a few examples.")
    st.write("This is an educational historical estimate. It does not cover current market conditions, trim or vehicle condition.")
