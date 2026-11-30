"""R3 prospective focused host fixture inventory. No fixtures executed here.
This manifest is not a receipt and does not authorize running tests."""
GEOMETRY=('central_modes','mirror','rotation','no_support','bad_axes','nonfinite','pred_target_consistency','root_layout')
PREDICTION=('constant','worsening','radial_clip','clock_gap','command_change','event','boundary','refresh','terminal','two_rows','precedence','nominal_shadow')
CYCLE=('first_sole','role_flip','three_sole','three_touch','three_transfer','safe_confirm','unsafe_sole','unsafe_swing','unsafe_touch','unsafe_transfer','loss','timeout30','confirm30','repeat_cancel','final_confirm','final_cancel','age150_confirm','age150_cancel','rollout_carry','epoch_cancel','cap','zero_quality')
REWARD=('signed_zero','outside_E','no_duplicate','negative_cycle','unsafe_cost','abort_cost','priority_cap','priority_taper','strict_final','milestone_distinct','native_identity')
BATCH=('standing_actual_8192x32','turning_actual_8192x32')
MUTATIONS=('each_persisted_material_field','each_dtype','base','delivered','before_carry','after_carry','native_safety','native_foot_xy','tracking','adjacent_shadow','reducer_partition','cycle_conservation','epoch_closure','generator_reverse')
def inventory():
    return dict(geometry=GEOMETRY,prediction=PREDICTION,cycle=CYCLE,reward=REWARD,batch=BATCH,mutations=MUTATIONS)
# Exact executable fixtures and per-field independent mutation construction
# remain a prerequisite before any R4 launch; do not equate this list with PASS.
