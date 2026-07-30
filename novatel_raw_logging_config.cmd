REM NovAtel ProPak6 Raw Observable Configuration Script
REM Send these commands via Serial / USB / Ethernet terminal to the NovAtel ProPak6 receiver.

UNLOGALL THISPORT
LOG RANGECMPB ONTIME 1
LOG RAWEPHEMB ONTIME 10
LOG BESTPOSB ONTIME 1
LOG RAWWAASFRAMEA ONCHANGED
SAVECONFIG
REM Receiver will now log binary RANGECMPB raw observables at 1 Hz alongside BESTPOS positions.
