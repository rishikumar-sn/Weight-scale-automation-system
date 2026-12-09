"""Compare stone masks against the pre-fix implementation on saved captures.

Writes evidence only under testing/stone-coverage; never updates saved sessions.
Pink pixel coverage measures color coverage, not annotated stone recall.
"""
from pathlib import Path
import importlib.util
import json
import sys
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'StoneDetection'), str(ROOT)]
import jewel_gem_hsv_report as stones
from backend.app.analysis.thread_segmentation import ThreadSegmenter, project_thread_mask

OUTPUT = ROOT.parent / 'testing/stone-coverage'
SESSIONS = [
    '20261028_120408_b21372c7',  # Reported pink necklace, attached thread.
    '20261027_182032_1894939b',  # Same beads in another placement.
    '20261024_152502_f448b5c3',  # Earlier pink bead capture.
    '20261024_131129_9886f1a5',  # Plain gold controls.
    '20261024_141233_6fd594a8',
    '20261027_124350_d295df66',
    '20261027_124653_3a6196d9',
    '20261027_130309_86bafb21',
    '20261027_164716_96872d89',
    '20261028_121155_37bf8134',
    '20261028_121255_e0725148',  # Green/red stones.
    '20261027_151454_6dbf54fc',  # Thread-only negative for additions.
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-before', action='store_true', help='Reuse existing pre-fix masks and reports')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    spec = importlib.util.spec_from_file_location('stone_v2_before', OUTPUT/'stone_analysis_v2_before.py')
    before = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(before)
    after = stones._stone_v2
    # Limit test inference threads, avoiding CPU oversubscription with the app.
    original_session = ort.InferenceSession
    def session(*args, **kwargs):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        return original_session(*args, sess_options=options, **kwargs)
    ort.InferenceSession = session
    segmenter = ThreadSegmenter(ROOT/'models/segmentation/thread.xml')
    summaries = []
    failures = []
    try:
        for sid in SESSIONS:
            state = json.loads((ROOT/'data/sessions'/sid/'manifest.json').read_text())
            item = state['classification']['items'][0]
            image = cv2.imread(item['paths']['working'])
            mask = cv2.imread(item['paths']['mask'], 0)
            raw_thread, _ = segmenter.detect(cv2.imread(state['paths']['original']))
            origin, bbox = state['rois']['processing'], item['bbox']
            thread = project_thread_mask(raw_thread, mask.shape,
                int(origin['x'])+int(bbox['x']), int(origin['y'])+int(bbox['y']))
            preset = stones.build_candidates_from_component_mask(image, (mask>0).astype(np.uint8),
                min_area=max(80, int(mask.size*.0005)), max_candidates=12,
                reject_border_touching=False, min_area_ratio_to_largest=.01)
            preset = [p for p in preset if stones.has_enough_gold_for_stone_detection(p['crop_bgr'],p['crop_mask'])]
            settings = state.get('analysis_settings') or state.get('settings_snapshot',{}).get('analysis',{})
            unions, reports = {}, {}
            for name, module in [('before', before), ('after', after)]:
                cached = OUTPUT/sid/name
                if name == 'before' and args.reuse_before and (cached/'mask.png').is_file():
                    unions[name] = cv2.imread(str(cached/'mask.png'),0)
                    reports[name] = json.loads((cached/'report.json').read_text())
                    continue
                print(f'{sid}: {name}', flush=True)
                stones._stone_v2 = module
                cv2.setRNGSeed(0)
                output = OUTPUT/sid/name
                result = stones.analyze_image_bgr(image, zoom_scale=1, preset_candidates=preset,
                    external_mask=mask, stone_exclusion_mask=thread,
                    color_correction=settings.get('color_correction'),
                    background_calibration=settings.get('background_calibration'),
                    analysis_normalization=settings.get('normalization'),
                    learned_stone_profiles=settings.get('learned_stone_profiles'), stone_v2_debug_dir=output)
                output.mkdir(parents=True,exist_ok=True)
                reports[name] = result['report']
                (output/'report.json').write_text(json.dumps(result['report'],indent=2))
                cv2.imwrite(str(output/'overlay.png'), result['result_gallery_bgr'])
                union = np.zeros(mask.shape,np.uint8)
                for index, candidate in enumerate(preset,1):
                    local_path = output/f'jewel_{index:02d}/05_refined_instances.png'
                    local = cv2.imread(str(local_path),0) if local_path.is_file() else None
                    if local is not None:
                        x,y,w,h = candidate['bbox_global']
                        union[y:y+h,x:x+w] |= local
                unions[name] = union
                cv2.imwrite(str(output/'mask.png'),union)
            added = (unions['after']>0)&(unions['before']==0)
            removed = (unions['before']>0)&(unions['after']==0)
            hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
            pink = (hsv[:,:,0]>=130)&(hsv[:,:,0]<=178)&(hsv[:,:,1]>=90)&(hsv[:,:,2]>=40)&(mask>0)&(thread==0)
            row = dict(session=sid, added_pixels=int(added.sum()), removed_pixels=int(removed.sum()),
                added_thread_pixels=int(np.sum(added&(thread>0))),
                before_count=reports['before']['stone_instance_count'], after_count=reports['after']['stone_instance_count'])
            if pink.sum()>1000:
                row.update(before_pink_coverage=float(np.mean(unions['before'][pink]>0)),
                    after_pink_coverage=float(np.mean(unions['after'][pink]>0)))
            # These controls have no pink bead strand; masks must be identical.
            if sid not in SESSIONS[:3]:
                if added.any() or removed.any():
                    failures.append(row)
            if row['added_thread_pixels'] or removed.any():
                failures.append(row)
            if sid==SESSIONS[0]:
                if row['after_pink_coverage'] <= .90:
                    failures.append(row)
            summaries.append(row)
            (OUTPUT/'verification.json').write_text(json.dumps(summaries,indent=2))
            print(json.dumps(row),flush=True)
        assert not failures, failures
    finally:
        stones._stone_v2 = after
        ort.InferenceSession = original_session


if __name__ == '__main__':
    main()
