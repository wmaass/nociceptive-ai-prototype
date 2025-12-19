# Next Steps - Updated Roadmap

**Date**: Current  
**Status**: Core OpenSim integration complete, ready for next phase

---

## 🎉 Recent Accomplishments

### ✅ Completed (This Session)
1. **InverseDynamicsTool Integration** - Working alternative to AnalyzeTool
2. **Force Estimation** - Improved moment-to-force conversion with validation
3. **GRF Support** - ExternalLoads XML conversion working
4. **Validation Framework** - Force estimates validated against literature

### ✅ System Status
- **InverseDynamicsTool**: ✅ Working (no states file needed)
- **Force Estimation**: ✅ Improved (angle-dependent, scaled)
- **CNT Generation**: ✅ Realistic (0.31-0.51 range)
- **Spatial Nociceptors**: ✅ Fully functional (4,124 units)

---

## 🎯 Immediate Next Steps (Priority Order)

### 1. Test with GRF Data ⏱️ 1-2 hours

**Status**: Ready to test  
**Why**: Validate that GRF improves moment accuracy

**Tasks**:
- [ ] Run InverseDynamicsTool with ExternalLoads XML
- [ ] Compare moments with/without GRF
- [ ] Validate that GRF improves force estimates
- [ ] Document differences

**Files**:
- `scripts/test_inverse_dynamics.py` - Already created
- `data/opensim_models/sample_grf.xml` - Ready to use

**Expected Outcome**: Confirmation that GRF improves accuracy

---

### 2. Validate CNT Patterns Against Clinical Data ⏱️ 2-3 hours

**Status**: System working, needs validation  
**Why**: Ensure CNT reflects realistic pain-like signals

**Tasks**:
- [ ] Compare CNT patterns to known pain trajectories
  - Normal gait: Low, stable CNT (0.1-0.2)
  - ACL injury: Elevated CNT (0.3-0.5), capsule/ACL dominant
  - OA: Elevated CNT (0.4-0.6), subchondral bone dominant
- [ ] Validate temporal patterns match gait cycle phases
- [ ] Check structure-specific activations are realistic
- [ ] Compare to biomechanics literature values

**Resources Needed**:
- Clinical pain trajectory data (if available)
- Biomechanics literature on joint forces
- Gait cycle phase definitions

**Expected Outcome**: Confidence that CNT reflects realistic pain-like signals

---

### 3. Integrate with Main Application ⏱️ 3-5 days

**Status**: Separate app working, needs integration  
**Why**: Make system usable for end users

**Tasks**:
- [ ] Connect `OpenSimNociceptorProvider` to main `app.py`
- [ ] Update dashboard to show spatial nociceptor activations
- [ ] Add visualization for per-structure activations
- [ ] Create comparison views (normal vs. injury scenarios)
- [ ] Add real-time CNT plotting
- [ ] Create scenario selection UI

**Files to Modify**:
- `nociceptive_prototype/app.py` - Add provider option
- `nociceptive_prototype/dashboard/index.html` - Add spatial visualizations
- `nociceptive_prototype/dashboard/ui_server.py` - Add endpoints

**Expected Outcome**: Fully integrated, user-friendly application

---

### 4. Test Multiple Scenarios ⏱️ 2-3 days

**Status**: Ready to test  
**Why**: Validate system across different pathologies

**Tasks**:
- [ ] Test ACL deficiency scenario
  - Expected: Elevated CNT, capsule/ACL dominant
  - Check: Instability patterns
- [ ] Test meniscus overload scenario
  - Expected: Elevated CNT, fat pad dominant
  - Check: Contact force patterns
- [ ] Test patellofemoral pain scenario
  - Expected: Elevated CNT, patellofemoral force dominant
  - Check: Flexion-dependent patterns
- [ ] Test osteoarthritis progression
  - Expected: Gradually increasing CNT, subchondral bone dominant
  - Check: Temporal progression patterns

**Expected Outcome**: Validated system across multiple pathologies

---

## 🔬 Research & Development (Next 1-2 Months)

### 5. Implement Computational Phase Model ⏱️ 1 week

**Status**: Concept defined, not implemented  
**Why**: Detect pain-like phases computationally

**Tasks**:
- [ ] Define phase detection rules based on CNT dynamics
  - Phase 0 (Safe): CNT < 0.2, stable
  - Phase 1 (Alarm): CNT spike > 0.3, rapid increase
  - Phase 2 (Adaptation): CNT 0.3-0.5, elevated but stable
  - Phase 3 (Sensitized): CNT > 0.5, slow decay
  - Phase 4 (Impairment): CNT > 0.7, task failure
- [ ] Implement phase transition detection
- [ ] Add phase visualization to dashboard
- [ ] Validate against clinical pain phases

**Files to Create**:
- `nociceptive_prototype/nfm/phase_model.py` - Phase detection
- `nociceptive_prototype/nfm/phase_transitions.py` - Transition logic

**Expected Outcome**: System can identify pain-like phases computationally

---

### 6. Implement Sequence Model for CNT Prediction ⏱️ 2 weeks

**Status**: Design discussed, not implemented  
**Why**: Predict future pain-like signals

**Tasks**:
- [ ] Design SSM architecture for CNT prediction
  - Input: Current CNT + biomechanical state
  - Output: Future CNT trajectory
  - Self-supervised learning from rule-based CNTs
- [ ] Implement Mamba/S4 model
- [ ] Train on generated CNT sequences
- [ ] Validate prediction accuracy

**Files to Create**:
- `nociceptive_prototype/nfm/cnt_predictor.py` - SSM model
- `nociceptive_prototype/nfm/training.py` - Training loop

**Expected Outcome**: Can predict pain-like signals before they occur

---

### 7. Add FEBio Integration ⏱️ 1-2 weeks

**Status**: Not started  
**Why**: More accurate tissue-level stress

**Tasks**:
- [ ] Set up FEBio interface
- [ ] Map FE mesh elements to spatial nociceptor grids
- [ ] Extract stress/strain fields from FEBio
- [ ] Integrate with OpenSim pipeline

**Files to Create**:
- `dkt/providers/febio_provider.py` - FEBio interface
- `dkt/providers/fe_mesh_mapper.py` - Mesh to grid mapping

**Expected Outcome**: More accurate tissue-level stress for nociceptors

---

## 📊 Quick Wins (Can Do Now)

1. **Fine-tune Scaling Factor** (30 min)
   - Adjust force estimation scaling based on validation
   - Test different scaling factors (0.6, 0.7, 0.8)
   - Choose best match to literature

2. **Add More Scenarios** (1-2 hours)
   - Create injury-specific motion patterns
   - Add to scenario config
   - Test CNT differences

3. **Improve Visualizations** (2-3 hours)
   - Better ASCII plots
   - Add structure heatmaps
   - Create comparison views

4. **Export Results** (1 hour)
   - JSON/CSV export for analysis
   - Add export button to dashboard
   - Include metadata

5. **Add Logging** (1 hour)
   - Track CNT statistics over time
   - Log force estimates
   - Save validation results

---

## 🎯 Recommended Order

### Week 1
1. Test with GRF (1-2 hours)
2. Validate CNT patterns (2-3 hours)
3. Fine-tune scaling factor (30 min)
4. Add more scenarios (1-2 hours)

### Week 2-3
5. Integrate with main app (3-5 days)
6. Test multiple scenarios (2-3 days)
7. Improve visualizations (2-3 hours)

### Month 2+
8. Implement phase model (1 week)
9. Sequence prediction model (2 weeks)
10. FEBio integration (1-2 weeks)

---

## 📋 Current System Capabilities

### ✅ Working
- Spatial nociceptor system (4,124 units)
- InverseDynamicsTool integration
- Force estimation from moments
- CNT generation (realistic variation)
- GRF support (XML conversion)
- Validation framework

### ⚠️ Needs Work
- AnalyzeTool (blocked, but InverseDynamicsTool works)
- Main app integration
- Phase model
- Sequence prediction

### 📋 Future
- FEBio integration
- Real-time processing
- Machine learning enhancements
- Multi-joint extension

---

## 🔗 Related Documentation

- `docs/INVERSEDYNAMICS_SUCCESS.md` - InverseDynamicsTool success
- `docs/FORCE_ESTIMATION_IMPROVEMENTS.md` - Force estimation improvements
- `docs/CURRENT_STATUS.md` - Overall system status
- `docs/OPENSIM_FIXES_PROGRESS.md` - Fix history

---

## 💡 Decision Points

**Question**: What should be the focus?

**Option A: Validation & Integration** (Recommended)
- Test with GRF
- Validate CNT patterns
- Integrate with main app
- **Goal**: Make system usable and validated

**Option B: Research Features**
- Implement phase model
- Sequence prediction
- **Goal**: Add novel AI contributions

**Option C: Both** (Balanced)
- Quick validation
- Then research features
- **Goal**: Balanced progress

**Recommendation**: **Option A** - Validate and integrate first, then add research features.

---

## ✅ Success Metrics

### Immediate (Next 2 Weeks)
- [ ] GRF tested and validated
- [ ] CNT patterns validated against literature
- [ ] Main app integrated
- [ ] Multiple scenarios tested

### Short-term (Next Month)
- [ ] Phase model implemented
- [ ] Dashboard with spatial visualizations
- [ ] Export functionality
- [ ] Documentation complete

### Long-term (Next 2-3 Months)
- [ ] Sequence prediction working
- [ ] FEBio integrated
- [ ] Paper-ready results
- [ ] User documentation

---

## 🚀 Ready to Start

The system is in excellent shape:
- ✅ Core functionality working
- ✅ OpenSim integration complete
- ✅ Force estimation validated
- ✅ Ready for next phase

**Recommended first step**: Test with GRF (1-2 hours) to validate the complete pipeline.

