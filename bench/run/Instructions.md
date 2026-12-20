# Running the benchmarks

Everything runs on one machine, for example one node of a cluster, from the root of
the repository. The full run starts up to 120 processes at once (`TOTAL`, step 8),
so use a node with many cores. If the cluster has a job scheduler (for example
SLURM), run steps 5 to 9 inside one job on one node.

1. Get the code

   ```
   git clone -b lib https://github.com/VasileiosVitaskos/0x4F6E5370617274616E.git
   cd 0x4F6E5370617274616E
   git log -1 --format=%h
   ```

   Keep the commit it prints; send it back with the results.

2. Get the classic SPARTAN code

   ```
   git clone https://github.com/TheDatumOrg/SPARTAN external/SPARTAN
   git -C external/SPARTAN checkout 5a19c3a51e358dc4858a0c0f60ed3b67aaec0ef9
   ```

3. Get the data

   Download `data.tar` from the link you received into the repository folder
   (`0x4F6E5370617274616E/`). It unpacks into `data/`, with `UCR`, `TSB-UAD`,
   `TSB-AD-U` and `TSB-AD-M` inside.

   ```
   tar -xf data.tar
   sha256sum -c --quiet bench/run/data.sha256 && echo "data OK"
   ```

   It must print `data OK`. After that `data.tar` can be deleted.

4. Set up Python

   ```
   cat bench/run/python-version.txt
   python3 --version
   ```

   The first two numbers must match (for example 3.12). If they do not, load that
   version first (for example `module load python/3.12`, or a conda environment
   with that version) and use it for the commands below.

   The commands create a virtual environment, install the same packages, compile
   the C library (`make lib`) and install the `onlinespartan` package from this
   folder:

   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r bench/run/requirements.txt
   make lib
   pip install -e .
   python -c "import onlinespartan; print('ok')"
   ```

   It must print `ok`.

5. Quick test (about 5 minutes)

   A small run on a few datasets, only to see that everything works. Its results
   (in `res/local`) are not used.

   ```
   WORKERS=8 bash bench/run/local/run_task1.sh
   ```

   The last lines must say `0 with errors`.

6. Full run

   Runs tasks 1 to 4 side by side and then task 5 alone. Task 5 measures time, so
   nothing else should run on the node while it runs. `nohup` keeps the run going
   after you log out, and everything it prints goes to `all.log`.

   ```
   source .venv/bin/activate
   nohup bash bench/run/cluster/run_all.sh > all.log 2>&1 &
   ```

7. Check progress

   ```
   cat all.log
   tail -c 300 res/cluster/logs/t*.log
   free -h
   ```

8. If it stops

   Run step 6 again. It continues where it stopped.

   If memory runs out (`free -h` shows almost nothing available, or a log says
   `Killed`), stop everything and start again with fewer processes:

   ```
   pkill -f bench/run/cluster; pkill -f bench/task
   TOTAL=60 WORKERS_BIG=6 WORKERS_S1=24 nohup bash bench/run/cluster/run_all.sh > all.log 2>&1 &
   ```

   Never delete `res/cluster`.

9. When `all.log` shows `task 5: done`

   ```
   tar -czf results.tgz res/cluster plots/out
   ```

   Send back `results.tgz` and the commit from step 1.
