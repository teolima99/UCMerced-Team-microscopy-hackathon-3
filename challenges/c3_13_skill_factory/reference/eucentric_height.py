"""Reference: the manufacturer's own autofocus (AutoScript, beam-tilt autofocus) with the stage height instead of the objective, called
again until the height no longer changes. The call stops with "no specimen contrast" when the specimen is in focus: that ends the
loop too. The AutoAligner of EDMORE, our reference before, makes the same call only once, at another magnification; it is in
`reference_published/`."""
from autoscript_tem_microscope_client.enumerations import CameraType, FocusMethod
from autoscript_tem_microscope_client.structures import RunBeamTiltAutoFocusSettings

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "the manufacturer's beam-tilt autofocus with stage Z, repeated", "parameters": {}}


def run(m, calls=4):
    m.optics.focusing.tem.defocus = 0.0
    for _ in range(calls):
        z = m.specimen.stage.position.z
        try:
            m.auto_functions.run_beam_tilt_auto_focus(RunBeamTiltAutoFocusSettings(
                camera_detector=CameraType.BM_CETA, focus_method=FocusMethod.STAGE_Z, maximum_iterations=6))
        except Exception:
            break
        if abs(m.specimen.stage.position.z - z) < 0.2e-6:
            break
    return {"z_m": m.specimen.stage.position.z}
