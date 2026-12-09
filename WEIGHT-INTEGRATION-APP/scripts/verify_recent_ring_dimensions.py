"""Replay uneven-band ring captures without changing saved sessions."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from offline_runtime import ROOT, configure


def main():
    configure()
    import cv2
    import numpy as np
    from Dimension.finger_ring_detector import measure_ring_ellipses, RingDimensionsUnavailable
    from backend.app.services.analysis_service import AnalysisService

    output = ROOT.parent / 'testing/ring-dimensions-20261114'
    output.mkdir(exist_ok=True)
    # An off-center thick band still has an independently measurable opening.
    # A thin or crossing silhouette must not gain this extra tolerance.
    for offset, thickness, accepted in ((0, 17, True), (13, 25, True),
                                         (25, 17, False), (12, 6, False)):
        image = np.full((320, 320, 3), 245, np.uint8)
        cv2.circle(image, (160 + offset, 160), 83 + thickness, (30, 130, 170), -1)
        cv2.circle(image, (160, 160), 83, (245, 245, 245), -1)
        try:
            outer, inner, evidence = measure_ring_ellipses(image, .1)
        except RingDimensionsUnavailable:
            assert not accepted, (offset, thickness)
        else:
            assert accepted, (offset, thickness)
            assert abs(max(inner[1]) * .1 - 16.6) < .2
            assert not evidence['is_open_ring_estimate']

    rows = []
    with tempfile.TemporaryDirectory(prefix='recent-ring-dimensions-') as temporary:
        temp = Path(temporary)
        service = object.__new__(AnalysisService)
        service.repository = type('Repo', (), {'session_dir': lambda _, sid: temp / sid})()
        for sid in ('20261114_164817_895c7929', '20261114_164943_de8bae16'):
            manifest = ROOT / 'data/sessions' / sid / 'manifest.json'
            original = manifest.read_bytes()
            state = json.loads(original)
            for source in state['classification']['items']:
                assert source['confirmed'] and source['confirmed_label'] == 'Finger Ring'
                item = copy.deepcopy(source)
                path = temp / f"{sid}_{item['index']}.png"
                shutil.copy2(item['paths']['working'], path)
                item['paths']['working'] = str(path)
                dims = service._run_dimension(state, item)
                assert dims['applicable'], dims
                assert not dims['is_open_ring_estimate']
                assert 15 < dims['inner_diameter_mm'] < 21
                artifact = output / f"{sid}_item_{item['index']:02d}.png"
                shutil.copy2(dims['image'], artifact)
                dims['image'] = str(artifact)
                rows.append(dict(session=sid, index=item['index'], dimensions=dims))
            assert hashlib.sha256(manifest.read_bytes()).digest() == hashlib.sha256(original).digest()
    assert len(rows) == 5
    (output / 'verification.json').write_text(json.dumps(rows, indent=2))
    print('PASS: five recent captured rings; centered/uneven bands; excessive-offset and crossing-boundary rejection; original sessions preserved')
    for row in rows:
        print(row['session'], row['index'], round(row['dimensions']['inner_diameter_mm'], 2))


if __name__ == '__main__':
    main()
