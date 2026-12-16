"""独立读取磁盘上的校正结果，用 mir_eval 复算 F1。"""
from contextlib import ExitStack
import mir_eval
import numpy as np
import pandas as pd
from src.common.io import (MODELS, PRED, SPECT, load_annotation, load_valid_tracks,
                           load_prediction, load_spectrogram)
from src.model.fusion import correct
from src.dsp.spectral_flux import onset_peaks, spectral_flux
from .run_fusion import OUT, PRED_OUT, compare


def main():
    scores = pd.read_csv(OUT/"per_track.csv",float_precision="round_trip").set_index(
        ["track_id","model","event"], verify_integrity=True)
    assert len(scores) == 11916
    err, pooled = [], {}
    with ExitStack() as stack:
        specs = stack.enter_context(np.load(SPECT))
        sources = {(m,k):stack.enter_context(np.load(folder/f"{m}.npz"))
                   for m in MODELS for k,folder in [("before",PRED),("after",PRED_OUT)]}
        for track in load_valid_tracks():
            mel = load_spectrogram(track,archive=specs)
            refs = load_annotation(track,frames=len(mel))
            flux = spectral_flux(mel)
            peaks,_ = onset_peaks(flux)
            for m in MODELS:
                raw, fused = [load_prediction(track,m,archive=sources[m,k]) for k in ("before","after")]
                assert np.array_equal(fused[0][np.searchsorted(raw[0],raw[1])],fused[1])
                for kind,ref,a,b,unchanged in zip(("beat","downbeat"),refs,raw,fused,
                                                 correct(*raw,peaks,flux,alpha=0)):
                    np.testing.assert_allclose(a,unchanged,rtol=0,atol=1e-12)
                    assert len(a)==len(b) and np.all(abs(a-b)<=.020000001)
                    row = scores.loc[track,m,kind]
                    for key,pred in (("before",a),("after",b)):
                        for ms in (30,50,70):
                            value = mir_eval.beat.f_measure(ref[ref>=5],pred[pred>=5],ms/1000)
                            err.append(abs(value-row[f"{key}_{ms}"]))
                    _, e = compare(ref,a,b)
                    pooled.setdefault((m[:-1],kind),[]).append(e)
    assert len(err)==71496 and max(err)<1e-10
    rows = []
    for (family,kind),chunks in pooled.items():
        a,b = np.concatenate(chunks).T
        for version,values in (("before",a),("after",b)):
            counts,bins = np.histogram(np.minimum(values,70),bins=np.arange(0,71,5))
            for left,count in zip(bins,counts):
                rows.append(dict(family=family,event=kind,version=version,left_ms=left,
                                 count=count,percent=100*count/len(a)))
    pd.DataFrame(rows).to_csv(OUT/"absolute_error_hist.csv",index=False)
    print("mir_eval checks",len(err),"max error",max(err))


if __name__ == "__main__":
    main()
