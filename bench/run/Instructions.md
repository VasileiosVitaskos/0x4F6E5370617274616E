# Running the benchmarks

1. Get the code

   ```
   git clone -b lib https://github.com/VasileiosVitaskos/0x4F6E5370617274616E.git
   cd 0x4F6E5370617274616E
   ```

2. Get the classic SPARTAN code

   ```
   git clone https://github.com/TheDatumOrg/SPARTAN external/SPARTAN
   git -C external/SPARTAN checkout 5a19c3a51e358dc4858a0c0f60ed3b67aaec0ef9
   ```

3. Get the data

   Get the data Download data.tar from the link you received into 0x4F6E5370617274616E/ it will create 0x4F6E5370617274616E/data/ , inside you should see: data/TSB-UAD/...  :

   ```
   tar -xf data.tar
   sha256sum -c --quiet bench/run/data.sha256 && echo "data OK"
   ```

   It must print `data OK`.

4. Set up Python

   ```
   cat bench/run/python-version.txt
   python3 --version
   ```

   The two versions must match. Then:
   creates venv, activates it, install the same dependencies, make lib(Compiles the C source code, there are some more make alias but you will not need them, check the Makefile for more info), pointer to folder onlinespartan/ basically installs onlinespartan packages, checks

   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r bench/run/requirements.txt
   make lib
   pip install -e .
   python -c "import onlinespartan; print('ok')"
   ```

   It must print `ok`.

5. Quick test (about 5 minutes) local does not mean pc, just a small run of very few datasets its results in res/local are not used

   ```
   WORKERS=8 bash bench/run/local/run_task1.sh
   ```

   The last lines must say `0 with errors`. 
 
6. Full run runs the full benchmark in the background, keeps it running after you log out and writes all output and errors to all.log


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

   If memory runs out (if free -h shows almost no available, or a log says Killed), stop everything and start again with fewer processes:

   ```
   pkill -f bench/run/cluster; pkill -f bench/task
   TOTAL=60 WORKERS_BIG=6 WORKERS_S1=24 nohup bash bench/run/cluster/run_all.sh > all.log 2>&1 &

   ```

   Never delete `res/cluster`.

9. When `all.log` shows `task 5: done`

   ```
   tar -czf results.tgz res/cluster plots/out
   ```

   Send `results.tgz` back.
