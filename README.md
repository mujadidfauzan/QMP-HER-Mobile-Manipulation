# Mobile QMP-HER di ManipulaTHOR

Implementasi Phase 0–3 untuk Mobile Pick-and-Place berbasis state simulator. Tiga environment berbagi action space diskret. Navigation dan Stationary Reaching memakai subset aksi masing-masing. Task placement memerlukan pickup dan release eksplisit, posisi tujuan yang sesuai, serta stabilitas pada support yang benar. Fase pelatihan primitive dan integrasi Q-switch mengikuti urutan dalam [PLAN.md](PLAN.md).

## Phase 0 dan keputusan implementasi

- QMP menggunakan Q-function tugas yang sedang diselesaikan untuk memilih usulan behavior policy. QMP-HER memakai primitive yang dipelajari sebelumnya untuk eksplorasi dan memakai HER pada replay. Baseline Phase 3 mengimplementasikan SAC-Discrete dengan dan tanpa HER. Perbandingan actor target dan primitive beku dimulai pada fase berikutnya. [QMP](https://arxiv.org/abs/2302.00671) · [QMP-HER](https://arxiv.org/abs/2310.01827v2) · [HER](https://arxiv.org/abs/1707.01495) · [SAC-Discrete](https://arxiv.org/abs/1910.07207)
- Task ini terinspirasi ArmPointNav dengan kontrak sukses placement sendiri. Fixture pilot di `FloorPlan1` memakai apel dan dua countertop. Split train, validation, dan test di manifest sengaja kosong sampai episode tambahannya dikualifikasi. Observasi privileged mencakup pose, status objek, dan sampel lokal dari grid posisi base yang dapat dicapai saat reset. Observasi ini belum mengukur collision clearance dinamis untuk muatan. [ManipulaTHOR](https://arxiv.org/abs/2104.11213) · [API ManipulaTHOR](https://ai2thor.allenai.org/manipulathor/documentation/)
- Build Unity dikunci pada `f0825767cd50d69f666c7f282e54abfe58f1e917` dan paket AI2-THOR pada 5.0.0. Pada build lokal, perubahan skala arm base 0–1 memberi rentang 0,451–1,801 m. Satu aksi release yang berhasil mencakup 20 sample settling dengan interval simulasi 0,1 s. Cek stabilitas memakai support yang sama, posisi dan rotasi antar-sample, serta flag `isMoving`. Log mencatat keputusan RL dan panggilan simulator secara terpisah.
- Timeout adalah limit eksternal sehingga target SAC tetap bootstrap dari observasi terakhir yang sebenarnya. Kegagalan fisik irrecoverable memiliki biaya absorbing `-1 / (1 - gamma)`. Future HER hanya mengambil state dalam episode yang sama. Validitas release berasal dari state transisi aktual. Varian placement-aware hanya menambahkan syarat valid placement pada sumber hindsight goal. [Terminasi dan truncation Gymnasium](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- Audit lisensi repo referensi mencatat Apache-2.0 untuk kode AI2-THOR dan MIT untuk kode ManipulaTHOR serta QMP-HER. Implementasi baseline ditulis berdasarkan paper dan API. Paket proyek memakai simulator dari instalasi atau cache pengguna. Redistribusi aset dan data benchmark memerlukan pemeriksaan sumbernya masing-masing. [AI2-THOR](https://github.com/allenai/ai2thor/blob/main/LICENSE) · [ManipulaTHOR](https://github.com/allenai/manipulathor/blob/4562eb8c2f67ff67e5b9ba3930da84b6023a58a4/LICENSE) · [QMP-HER](https://github.com/franroldans/qmp-her/blob/494224c6a8021038d9b398ed78da40c3c0da2649/LICENSE)

## Jalankan dari root proyek

Perintah berikut memakai `.venv` proyek dan source tree. Setup lokal telah diuji dengan Python 3.10, Gymnasium 1.3.0, NumPy 2.2.6, dan PyTorch 2.6.0 CPU. PyTorch dan dependensi yang kurang dipakai ulang dari instalasi lokal melalui hard link.

```bash
export PYTHONPATH="$PWD/src"
.venv/bin/python -m unittest discover -s tests -v
RUN_THOR=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m mobile_qmp_her.scripted_demo --output runs/placement-trajectory.json
.venv/bin/python -m mobile_qmp_her.train --config configs/phase3-local.json --output runs/toy-baseline
.venv/bin/python -m mobile_qmp_her.evaluate runs/toy-baseline/checkpoint.pt --episodes 40
```

Bandingkan baseline tanpa HER dengan menambahkan `--method M0` dan memakai direktori output baru. Untuk pilot placement singkat di CPU, gunakan perintah berikut.

```bash
.venv/bin/python -m mobile_qmp_her.train --task placement --num-envs 2 --steps 96 \
  --horizon 12 --warmup 24 --batch-size 16 --utd 0.25 --output runs/placement-pilot
```

Collector membuka Unity per worker secara bergelombang lalu menjalankan langkah batch secara sinkron. Trajektori tetap terpisah per worker, termasuk state akhir sebelum reset. Kegagalan komunikasi menghentikan run dan dilaporkan terpisah dari kegagalan tugas. Checkpoint mendukung evaluasi dan menyimpan optimizer serta RNG. Resume persis dengan state Unity dan isi replay masih di luar implementasi ini.

### Hasil pilot lokal

- Rollout terprogram berhasil melepaskan apel di countertop tujuan dalam 33 aksi policy dan 53 panggilan simulator selama rollout. [Trajektori](runs/phase1-scripted-trace.json)
- SAC-Discrete + HER menjalankan 1.600 transisi toy dan 381 update. Actor dari checkpoint mencapai sukses pada 40 dari 40 episode evaluasi toy. [Log training](runs/phase3-toy-final/progress.jsonl) · [Evaluasi](runs/phase3-toy-final/eval.json)
- Dua instance Unity mengumpulkan 192 transisi placement dan menjalankan 24 update SAC. Pilot ini menghasilkan nol placement sukses dan nol hindsight reward positif. [Log training](runs/phase3-thor-placement-final/progress.jsonl)

## PC remote

Profil [phase3-remote.json](configs/phase3-remote.json) memakai CUDA, CloudRendering, dan 64 worker. Jumlah environment bisa diatur lewat `--num-envs`, termasuk 128. Instal driver NVIDIA dan wheel PyTorch yang mendukung Blackwell di mesin remote, lalu verifikasi satu instance dan ukur stabilitas scaling sesuai [G3 di PLAN.md](PLAN.md#132-scaling-gate-g3). Gunakan konfigurasi sensor dan rasio update per transisi yang sama saat membandingkan throughput. [CloudRendering AI2-THOR](https://ai2thor.allenai.org/ithor/documentation/#headless-setup) · [Dukungan Blackwell PyTorch](https://pytorch.org/blog/pytorch-2-7/)

Setiap run menyimpan konfigurasi dan versi paket di `run.json`, metrik agregat di `progress.jsonl`, metrik episode di `episodes.jsonl`, dan checkpoint di `checkpoint.pt`. Untuk placement, log juga mencatat langkah pickup, release, valid placement, perpindahan objek, dan statistik hindsight. Metrik pilot memverifikasi pipeline. Klaim sample efficiency memerlukan perbandingan seed dan evaluasi held-out pada fase eksperimen.
