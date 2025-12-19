# Next Steps for Nociceptive AI System

## 🎯 Immediate Priorities (Next 1-2 Weeks)

### 1. Complete OpenSim Inverse Dynamics Integration

**Status**: ⚠️ Partial - States generation working, AnalyzeTool blocked

**Completed**:
- ✅ Fixed `generate_states_from_coordinates()` API issues
- ✅ Fixed Vector constructor (use `osim.Vector(size, value)`)
- ✅ Fixed state variable extraction (230 state variables)
- ✅ States file generation working (101 frames, 230 vars)
- ✅ GRF data generation ready

**Remaining**:
- ⚠️ AnalyzeTool still rejects states file (internal verification issue)
- [ ] Test `InverseDynamicsTool` as alternative (may not need states file)
- [ ] Validate joint forces against literature (2-4x BW expected) - once analysis works

**Current Workaround**: System uses improved kinematic estimates (providing good CNT variation)

**Files Modified**:
- `dkt/providers/opensim_analysis.py` - All API fixes complete
- `scripts/run_opensim_pipeline.py` - Ready for testing

**Next Action**: Test `InverseDynamicsTool` with GRF file (see `docs/CURRENT_STATUS.md`)

---

### 2. Validate CNT Patterns Against Clinical Data

**Status**: System working, needs validation

**Tasks**:
- [ ] Compare CNT patterns to known pain trajectories
  - Normal gait: Low, stable CNT
  - ACL injury: Elevated CNT, capsule/ACL dominant
  - OA: Elevated CNT, subchondral bone dominant
- [ ] Validate force ranges against biomechanics literature
  - Joint forces: 2-4x body weight (stance)
  - Ligament strains: 0.02-0.08 (normal), >0.10 (injury risk)
- [ ] Check temporal patterns match gait cycle phases

**Expected Outcome**: Confidence that CNT reflects realistic pain-like signals

**Resources Needed**:
- Biomechanics literature values
- Clinical pain trajectory data (if available)

---

### 3. Integrate with Main Application

**Status**: Separate app working, needs integration

**Tasks**:
- [ ] Connect `OpenSimNociceptorProvider` to main `app.py`
- [ ] Update dashboard to show spatial nociceptor activations
- [ ] Add visualization for per-structure activations
- [ ] Create comparison views (normal vs. injury scenarios)

**Files to Modify**:
- `nociceptive_prototype/app.py` - Add provider option
- `nociceptive_prototype/dashboard/index.html` - Add spatial visualizations
- `nociceptive_prototype/dashboard/ui_server.py` - Add endpoints

---

## 🔬 Research & Development (Next 1-2 Months)

### 4. Implement Sequence Model for Future CNT Prediction

**Status**: Design discussed, not implemented

**Tasks**:
- [ ] Design SSM architecture for CNT prediction
  - Input: Current CNT + biomechanical state
  - Output: Future CNT trajectory
  - Self-supervised learning from rule-based CNTs
- [ ] Implement Mamba/S4 model
- [ ] Train on generated CNT sequences
- [ ] Validate prediction accuracy

**Expected Outcome**: Can predict pain-like signals before they occur

**Files to Create**:
- `nociceptive_prototype/nfm/cnt_predictor.py` - SSM model
- `nociceptive_prototype/nfm/training.py` - Training loop

---

### 5. Implement Computational Phase Model

**Status**: Concept defined, not implemented

**Tasks**:
- [ ] Define phase detection rules based on CNT dynamics
  - Phase 0 (Safe): CNT < threshold, stable
  - Phase 1 (Alarm): CNT spike, rapid increase
  - Phase 2 (Adaptation): CNT elevated but stable
  - Phase 3 (Sensitized): CNT high, slow decay
  - Phase 4 (Impairment): CNT very high, task failure
- [ ] Implement phase transition detection
- [ ] Add phase visualization to dashboard
- [ ] Validate against clinical pain phases

**Expected Outcome**: System can identify pain-like phases computationally

**Files to Create**:
- `nociceptive_prototype/nfm/phase_model.py` - Phase detection
- `nociceptive_prototype/nfm/phase_transitions.py` - Transition logic

---

### 6. Add FEBio Integration for Detailed Tissue Stress

**Status**: Not started

**Tasks**:
- [ ] Set up FEBio interface
- [ ] Map FE mesh elements to spatial nociceptor grids
- [ ] Extract stress/strain fields from FEBio
- [ ] Integrate with OpenSim pipeline

**Expected Outcome**: More accurate tissue-level stress for nociceptors

**Files to Create**:
- `dkt/providers/febio_provider.py` - FEBio interface
- `dkt/providers/fe_mesh_mapper.py` - Mesh to grid mapping

---

## 📊 Validation & Testing (Ongoing)

### 7. Comprehensive Scenario Testing

**Tasks**:
- [ ] Test all injury scenarios:
  - ACL deficiency
  - Meniscus overload
  - Patellofemoral pain
  - Osteoarthritis progression
- [ ] Compare CNT patterns across scenarios
- [ ] Validate dominant sources match expected anatomy
- [ ] Check temporal patterns are realistic

**Expected Outcome**: Confidence in system across multiple pathologies

---

### 8. Performance Optimization

**Tasks**:
- [ ] Profile spatial nociceptor processing
- [ ] Optimize grid operations (vectorization)
- [ ] Cache analysis results
- [ ] Parallel processing for multiple scenarios

**Expected Outcome**: Faster processing for real-time applications

---

## 📝 Documentation & Publication

### 9. Prepare ICML 2026 Submission

**Tasks**:
- [ ] Finalize paper scope (focused contribution)
- [ ] Document spatial nociceptor architecture
- [ ] Create figures showing:
  - Nociceptor grid architecture
  - CNT variation patterns
  - Phase transitions
- [ ] Write methods section
- [ ] Prepare code repository

**Key Contribution**: First computational nociceptive phase model for biomechanical twins

---

### 10. Create User Documentation

**Tasks**:
- [ ] API documentation
- [ ] Tutorial: Running your first simulation
- [ ] Tutorial: Adding new scenarios
- [ ] Tutorial: Integrating with your OpenSim models
- [ ] FAQ: Common issues and solutions

**Files to Create**:
- `docs/TUTORIAL.md`
- `docs/API_REFERENCE.md`
- `docs/FAQ.md`

---

## 🚀 Advanced Features (Future)

### 11. Real-Time Processing

**Tasks**:
- [ ] Stream processing for live motion capture
- [ ] Real-time CNT computation
- [ ] Live visualization dashboard

### 12. Machine Learning Enhancements

**Tasks**:
- [ ] Learn nociceptor thresholds from data
- [ ] Adaptive sensitivity based on history
- [ ] Personalized pain profiles

### 13. Multi-Joint Extension

**Tasks**:
- [ ] Extend to hip, ankle, spine
- [ ] Cross-joint nociceptor interactions
- [ ] Full-body pain model

---

## 📋 Quick Reference: Current Status

| Component | Status | Next Action |
|-----------|--------|-------------|
| Spatial Nociceptors | ✅ Working | Optimize performance |
| CNT Variation | ✅ Fixed | Validate patterns |
| OpenSim Integration | ⚠️ Partial | Fix states generation |
| Inverse Dynamics | ⚠️ Structure ready | Complete API fixes |
| GRF Generation | ✅ Complete | Use in analyses |
| Phase Model | 📋 Designed | Implement |
| Sequence Prediction | 📋 Designed | Implement |
| Main App Integration | 📋 Pending | Connect provider |
| Dashboard Updates | 📋 Pending | Add visualizations |

---

## 🎯 Recommended Order

**Week 1-2**:
1. Fix OpenSim states generation → Get inverse dynamics working
2. Validate CNT patterns → Ensure realistic signals
3. Integrate with main app → Make it usable

**Week 3-4**:
4. Implement phase model → Add computational phases
5. Test all scenarios → Comprehensive validation
6. Optimize performance → Make it fast

**Month 2+**:
7. Sequence prediction model → Future CNT prediction
8. FEBio integration → Detailed tissue stress
9. Paper preparation → ICML submission

---

## 💡 Quick Wins (Can Do Now)

1. **Add more scenarios**: Create injury-specific motion patterns
2. **Improve visualizations**: Better ASCII plots, add structure heatmaps
3. **Add logging**: Track CNT statistics over time
4. **Create comparison tool**: Side-by-side scenario comparison
5. **Export results**: JSON/CSV export for analysis

---

## 🔗 Related Documentation

- `docs/OPENSIM_INTEGRATION_STATUS.md` - Current OpenSim status
- `docs/IMPROVEMENTS_SUMMARY.md` - What we've accomplished
- `docs/CNT_SIGNAL_TAXONOMY.md` - Signal classification
- `docs/AI_CONTRIBUTIONS.md` - Paper contributions

