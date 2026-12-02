# Brain Rewire V9 (`LYCAST v9.0`) — Phase I Scientific Development Log

Strictly internal Phase I corpus (14 active arms + 6 controls + 3h sleep; ZERO Phase II external access).

## Iteration 1 — Iter 1: Pure first-principles additive + soft-bounded C_b=0.65 + EB twins + control-calibrated LOO-cohort M0_RTM + universal kappa_0=0.50
- **Elapsed:** `1590.8 s` | **All Gates Pass:** `False` (A=`True`, I-1=`False`, I-2=`False`, I-3=`False`, I-4=`False`)
- **Config:** coupling=`additive`, `C_b=0.65`, `kappa_0=0.5`, `c_norm=0.0`, `gate_bcm_by_drive=False`, `rtm_target=loo_cohort` (`gamma_RTM=2.340587`), `eb_pow=1.0`, `ds005598_task_map=False`
- **14-Arm `M3_STC_Core` Params:** `eta=2.237, alpha=12.000, gamma=3.906`
- **Gate I-1 (14-arm):** `dEBIC(M3-RTM)=+33.94` (p=`0.004`), `dEBIC(M3-M2)=-6.02` (p=`0.0956`), `dEBIC(M3-Lin2R)=-0.82` (p=`0.9124`)
- **Gate I-1 (Leave-`ds002766`-Out):** `dEBIC(M3-RTM)=+32.02` (p=`0.004`), `dEBIC(M3-M2)=-3.44` (p=`0.004`), `dEBIC(M3-Lin2R)=-0.78` (p=`0.8884`)
- **Gate I-2 (14-Fold LOIO):** `ds007022` bounded=`True`, beats `M0_RTM`=`8/14` (med=`+2.07%`), beats `M_Lin2R`=`5/14` (med=`-0.17%`)
- **Gate I-3 (Controls & RCT DiD):** Control Synaptic FA=`1/6`, Pooled RCT DiD Tgt cos=`+0.0775`, Tgt MSE gain=`-0.62%`
- **Gate I-4 (Personalization, n=331):** WB(vsSwp diff=`+3.49e-05` p=`0.0`, vsGrp diff=`+6.74e-03` p=`0.0`), Tgt(vsSwp p=`0.0`, vsGrp p=`0.0`), Cos(vsSwp diff=`+0.0161` p=`0.1031`, vsGrp diff=`+0.0052` p=`0.59192`)
- **3h Sleep Boundary (`ds000201`):** `rtm_wb_mse=0.001066`, `m3_wb_mse=0.011059`, `cos_wb=-0.5342`

## Iteration 2 — Iter 2: Scale-invariant multiplicative coupling + soft-bounded capture C_b=0.65 (cures Iter 1 additive sign-leakage on ds002766/ds004021 & s_W(indiv) overshoot in Gate I-4)
- **Elapsed:** `1154.9 s` | **All Gates Pass:** `False` (A=`True`, I-1=`False`, I-2=`False`, I-3=`True`, I-4=`False`)
- **Config:** coupling=`multiplicative`, `C_b=0.65`, `kappa_0=0.5`, `c_norm=0.0`, `gate_bcm_by_drive=False`, `rtm_target=loo_cohort` (`gamma_RTM=2.340587`), `eb_pow=1.0`, `ds005598_task_map=False`
- **14-Arm `M3_STC_Core` Params:** `eta=0.350, alpha=12.000, gamma=0.000`
- **Gate I-1 (14-arm):** `dEBIC(M3-RTM)=+1.61` (p=`0.008`), `dEBIC(M3-M2)=-0.19` (p=`0.0199`), `dEBIC(M3-Lin2R)=-7.75` (p=`0.996`)
- **Gate I-1 (Leave-`ds002766`-Out):** `dEBIC(M3-RTM)=-5.93` (p=`0.008`), `dEBIC(M3-M2)=-6.83` (p=`0.996`), `dEBIC(M3-Lin2R)=-5.98` (p=`1.0`)
- **Gate I-2 (14-Fold LOIO):** `ds007022` bounded=`False`, beats `M0_RTM`=`9/14` (med=`+1.18%`), beats `M_Lin2R`=`5/14` (med=`-0.46%`)
- **Gate I-3 (Controls & RCT DiD):** Control Synaptic FA=`0/6`, Pooled RCT DiD Tgt cos=`+0.1742`, Tgt MSE gain=`+1.08%`
- **Gate I-4 (Personalization, n=331):** WB(vsSwp diff=`+6.72e-05` p=`0.6111`, vsGrp diff=`+4.28e-05` p=`0.06238`), Tgt(vsSwp p=`0.76449`, vsGrp p=`0.77853`), Cos(vsSwp diff=`-0.0037` p=`0.26478`, vsGrp diff=`-0.0293` p=`0.00334`)
- **3h Sleep Boundary (`ds000201`):** `rtm_wb_mse=0.001066`, `m3_wb_mse=0.001331`, `cos_wb=-0.263`

## Iteration 3 — Iter 3: Structurally-gated hybrid coupling (hw=0.50) + normalized logistic saturation C_b=0.30 + noise-invariant s_W=mean(d0)/(3*sqrt(N))
- **Elapsed:** `1130.0 s` | **All Gates Pass:** `False` (A=`True`, I-1=`True`, I-2=`False`, I-3=`True`, I-4=`False`)
- **Config:** coupling=`hybrid` (hw=`0.5`, noise_inv_sw=`True`), `C_b=0.3`, `kappa_0=0.5`, `c_norm=0.0`, `gate_bcm_by_drive=False`, `rtm_target=loo_cohort` (`gamma_RTM=2.340587`), `eb_pow=1.0`, `ds005598_task_map=False`
- **14-Arm `M3_STC_Core` Params:** `eta=2.231, alpha=12.000, gamma=3.807`
- **Gate I-1 (14-arm):** `dEBIC(M3-RTM)=+42.00` (p=`0.004`), `dEBIC(M3-M2)=+10.52` (p=`0.004`), `dEBIC(M3-Lin2R)=+11.13` (p=`0.004`)
- **Gate I-1 (Leave-`ds002766`-Out):** `dEBIC(M3-RTM)=+37.35` (p=`0.004`), `dEBIC(M3-M2)=+8.05` (p=`0.004`), `dEBIC(M3-Lin2R)=+8.69` (p=`0.008`)
- **Gate I-2 (14-Fold LOIO):** `ds007022` bounded=`True`, beats `M0_RTM`=`10/14` (med=`+4.55%`), beats `M_Lin2R`=`6/14` (med=`-0.50%`)
- **Gate I-3 (Controls & RCT DiD):** Control Synaptic FA=`0/6`, Pooled RCT DiD Tgt cos=`+0.3725`, Tgt MSE gain=`+11.14%`
- **Gate I-4 (Personalization, n=331):** WB(vsSwp diff=`-9.26e-05` p=`0.00163`, vsGrp diff=`+2.36e-04` p=`0.9241`), Tgt(vsSwp p=`0.00102`, vsGrp p=`0.09253`), Cos(vsSwp diff=`+0.0216` p=`0.05922`, vsGrp diff=`-0.0145` p=`0.21572`)
- **3h Sleep Boundary (`ds000201`):** `rtm_wb_mse=0.001066`, `m3_wb_mse=0.011024`, `cos_wb=-0.5015`

## Iteration 4 — Iter 4: Weber-Fechner log-power BCM (2*ln(a/th)) + hybrid(0.50) + C_b=0.25 + delta_bound=0.90 + noise-invariant s_W + pre-scan spectral-abscissa parity + multi-start Powell
- **Elapsed:** `1221.4 s` | **All Gates Pass:** `False` (A=`True`, I-1=`True`, I-2=`False`, I-3=`True`, I-4=`False`)
- **Config:** coupling=`hybrid` (hw=`0.5`, bcm=`log_weber`, noise_inv_sw=`True`), `C_b=0.25`, `kappa_0=0.5`, `c_norm=0.0`, `gate_bcm_by_drive=False`, `rtm_target=loo_cohort` (`gamma_RTM=2.340587`), `eb_pow=1.0`, `ds005598_task_map=False`
- **14-Arm `M3_STC_Core` Params:** `eta=1.550, alpha=12.000, gamma=4.000`
- **Gate I-1 (14-arm):** `dEBIC(M3-RTM)=+36.17` (p=`0.004`), `dEBIC(M3-M2)=+9.10` (p=`0.008`), `dEBIC(M3-Lin2R)=+18.37` (p=`0.004`)
- **Gate I-1 (Leave-`ds002766`-Out):** `dEBIC(M3-RTM)=+31.33` (p=`0.004`), `dEBIC(M3-M2)=+5.38` (p=`0.004`), `dEBIC(M3-Lin2R)=+14.59` (p=`0.004`)
- **Gate I-2 (14-Fold LOIO):** `ds007022` bounded=`False`, beats `M0_RTM`=`9/14` (med=`+4.62%`), beats `M_Lin2R`=`11/14` (med=`+3.69%`)
- **Gate I-3 (Controls & RCT DiD):** Control Synaptic FA=`0/6`, Pooled RCT DiD Tgt cos=`+0.4281`, Tgt MSE gain=`+11.96%`
- **Gate I-4 (Personalization, n=331):** WB(vsSwp diff=`-4.05e-04` p=`0.0`, vsGrp diff=`-6.94e-05` p=`0.13354`), Tgt(vsSwp p=`0.0`, vsGrp p=`0.01007`), Cos(vsSwp diff=`+0.0338` p=`0.00245`, vsGrp diff=`+0.0095` p=`0.28859`)
- **3h Sleep Boundary (`ds000201`):** `rtm_wb_mse=0.001066`, `m3_wb_mse=0.022739`, `cos_wb=-0.4561`

## Iteration 5 — Hybrid (hw=0.60) + Weber-Fechner log-power BCM + tighter capture bound C_b=0.20 + zero-knob finite-timescale causal MOU resolvent (omega=mean(d0)) + Girko spectral-parity EB twins
- **Elapsed:** `1488.0 s` | **All Gates Pass:** `False` (A=`True`, I-1=`False`, I-2=`False`, I-3=`False`, I-4=`False`)
- **Config:** coupling=`hybrid` (hw=`0.6`, bcm=`log_weber`, noise_inv_sw=`True`), `C_b=0.2`, `kappa_0=0.5`, `c_norm=0.0`, `gate_bcm_by_drive=False`, `rtm_target=loo_cohort` (`gamma_RTM=2.340587`), `eb_pow=1.0`, `ds005598_task_map=False`
- **14-Arm `M3_STC_Core` Params:** `eta=1.175, alpha=8.121, gamma=1.282`
- **Gate I-1 (14-arm):** `dEBIC(M3-RTM)=+13.32` (p=`0.004`), `dEBIC(M3-M2)=-10.49` (p=`1.0`), `dEBIC(M3-Lin2R)=-2.34` (p=`1.0`)
- **Gate I-1 (Leave-`ds002766`-Out):** `dEBIC(M3-RTM)=+11.09` (p=`0.004`), `dEBIC(M3-M2)=-12.04` (p=`1.0`), `dEBIC(M3-Lin2R)=-4.40` (p=`1.0`)
- **Gate I-2 (14-Fold LOIO):** `ds007022` bounded=`True`, beats `M0_RTM`=`9/14` (med=`+2.58%`), beats `M_Lin2R`=`12/14` (med=`+4.60%`)
- **Gate I-3 (Controls & RCT DiD):** Control Synaptic FA=`1/6`, Pooled RCT DiD Tgt cos=`+0.4501`, Tgt MSE gain=`+13.56%`
- **Gate I-4 (Personalization, n=331):** WB(vsSwp diff=`-1.18e-04` p=`6e-05`, vsGrp diff=`+2.27e-04` p=`0.48308`), Tgt(vsSwp p=`6e-05`, vsGrp p=`0.15513`), Cos(vsSwp diff=`+0.0165` p=`0.04288`, vsGrp diff=`-0.0089` p=`0.72842`)
- **3h Sleep Boundary (`ds000201`):** `rtm_wb_mse=0.001066`, `m3_wb_mse=0.019478`, `cos_wb=-0.4575`

## Iteration 6 — Final bounded Phase I iteration: Hybrid (hw=0.45) + Weber-Fechner log-power BCM + tight capture bound C_b=0.18 (delta_bound=0.80) + exact-ODE nested certification + Girko spectral-parity EB twins
- **Elapsed:** `1537.3 s` | **All Gates Pass:** `False` (A=`True`, I-1=`True`, I-2=`True`, I-3=`True`, I-4=`False`)
- **Config:** coupling=`hybrid` (hw=`0.45`, bcm=`log_weber`, noise_inv_sw=`True`), `C_b=0.18`, `kappa_0=0.5`, `c_norm=0.0`, `gate_bcm_by_drive=False`, `rtm_target=loo_cohort` (`gamma_RTM=2.340587`), `eb_pow=1.0`, `ds005598_task_map=False`
- **14-Arm `M3_STC_Core` Params:** `eta=1.550, alpha=12.000, gamma=4.000`
- **Gate I-1 (14-arm):** `dEBIC(M3-RTM)=+42.53` (p=`0.004`), `dEBIC(M3-M2)=+12.81` (p=`0.008`), `dEBIC(M3-Lin2R)=+21.77` (p=`0.004`)
- **Gate I-1 (Leave-`ds002766`-Out):** `dEBIC(M3-RTM)=+39.07` (p=`0.004`), `dEBIC(M3-M2)=+10.50` (p=`0.004`), `dEBIC(M3-Lin2R)=+19.91` (p=`0.004`)
- **Gate I-2 (14-Fold LOIO):** `ds007022` bounded=`True`, beats `M0_RTM`=`10/14` (med=`+5.20%`), beats `M_Lin2R`=`12/14` (med=`+3.10%`)
- **Gate I-3 (Controls & RCT DiD):** Control Synaptic FA=`0/6`, Pooled RCT DiD Tgt cos=`+0.5091`, Tgt MSE gain=`+20.27%`
- **Gate I-4 (Personalization, n=331):** WB(vsSwp diff=`-2.56e-04` p=`0.0`, vsGrp diff=`+2.90e-06` p=`0.21024`), Tgt(vsSwp p=`0.0`, vsGrp p=`0.00549`), Cos(vsSwp diff=`+0.0276` p=`0.01327`, vsGrp diff=`+0.0018` p=`0.57733`)
- **3h Sleep Boundary (`ds000201`):** `rtm_wb_mse=0.001066`, `m3_wb_mse=0.021292`, `cos_wb=-0.449`

