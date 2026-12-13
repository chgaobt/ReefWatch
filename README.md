# ReefWatch

Software for the ReefWatch Capstone project. This repo includes the simulation code for Unreal
Engine, the segmentation model training, and the mission FSM and networking code.

## Run the demo

Board powered on, Ethernet cable in, laptop charger in, motor secured. Then, from the repo folder:

```powershell
.\demo\run_demo.cmd
```

It asks for the board's sudo password, loads the FPGA, starts the board programs and opens Unreal.
In the game: **Tab** shows the full health map. Close Unreal to finish: the script stops the motor,
copies the results to `out\` and powers the board off. Wait for **SAFE TO UNPLUG**.
