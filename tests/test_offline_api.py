from io import BytesIO
import json
import pytest
from marketlab.clock import STEP_MS, closed_candles
from marketlab.demo import example, local_request, run
from marketlab.http_api import application, MAX_BODY

def test_structure_is_repeatable_and_forming_bar_is_excluded():
    assert run()==run()
    a,b=example(),example()
    for rows in b["bars"].values(): rows[-1]["close"]*=25
    status,result=local_request("/v1/structure",a)
    assert (status,result)==local_request("/v1/structure",b)
    assert status==200 and result["evidence"]["pairwise_pairs"]==3 and result["observations"]==24

def test_timezones_and_close_boundaries():
    t=946684800000
    rows=[{"ts":"2000-01-01T01:00:00+01:00","close":7.},{"ts":t+STEP_MS,"close":80.}]
    assert not len(closed_candles(rows,t+STEP_MS-1)[0])
    ends,values=closed_candles(rows,t+STEP_MS)
    assert ends.tolist()==[t+STEP_MS] and values.tolist()==[7.]
    with pytest.raises(ValueError):closed_candles([dict(ts="2000-01-01T00:00:00",close=7.)],t)
    with pytest.raises(ValueError):closed_candles([rows[0],rows[0]],t+STEP_MS)
    assert local_request("/v1/structure",dict(example(),bars={"SYNTHA":rows}))[0]==422

def test_bootstrap_limits():
    d=dict(closes=[100.]*32,paths=12,horizon=4,seed=5)
    status,bootstrap=local_request("/v1/bootstrap",d)
    assert status==200 and bootstrap["terminalValues"]==[100.]*12
    assert local_request("/v1/bootstrap",dict(d,paths=257))[0]==422
    assert local_request("/v1/bootstrap",dict(d,closes=[float("nan")]*32))[0]==422

def req(method,path,b,ct="application/json",n=None):
    seen=[]; result=application({"REQUEST_METHOD":method,"PATH_INFO":path,"CONTENT_TYPE":ct,"CONTENT_LENGTH":str(len(b) if n is None else n),"wsgi.input":BytesIO(b)},lambda s,h:seen.append(s))
    return (seen[0].split()[0],json.loads(b"".join(result)))
def test_transport_errors_and_health():
    assert req("GET","/health",b"")[1]=={"ok":True,"storage":"none"}
    assert req("POST","/unknown",b"{}")[0]=="404"
    assert req("GET","/v1/structure",b"")[0]=="405"
    assert req("POST","/v1/structure",b"[]","text/plain")[0]=="415"
    assert req("POST","/v1/structure",b"",n="")[0]=="411"
    assert req("POST","/v1/structure",b"",n=MAX_BODY+1)[0]=="413"
    assert req("POST","/v1/structure",b"{}","application/json",n=5)[0]=="422"
