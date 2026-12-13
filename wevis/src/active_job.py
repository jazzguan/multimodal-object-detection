"""Keep Windows awake on AC for a specified live training process only."""
import ctypes as c
import sys
from ctypes import wintypes as w


def supervise(pid):
    k = c.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.restype=w.HANDLE
    k.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD]
    k.WaitForSingleObject.argtypes=[w.HANDLE,w.DWORD]
    k.WaitForSingleObject.restype=w.DWORD
    k.CloseHandle.argtypes=[w.HANDLE]
    k.SetThreadExecutionState.argtypes=[w.DWORD]
    k.SetThreadExecutionState.restype=w.DWORD
    handle=k.OpenProcess(0x00100000,False,pid)  # SYNCHRONIZE only
    if not handle:raise c.WinError(c.get_last_error())
    status=(c.c_ubyte*12)()
    last=None
    try:
        while True:
            if not k.GetSystemPowerStatus(c.byref(status)):raise c.WinError(c.get_last_error())
            ac=status[0]==1
            if ac!=last:
                if not k.SetThreadExecutionState(0x80000000 | int(ac)):raise c.WinError(c.get_last_error())
                print('PID',pid,'active AC request',ac,flush=True);last=ac
            result=k.WaitForSingleObject(handle,25000)
            if result==0:break
            if result!=258:raise c.WinError(c.get_last_error())
    finally:
        k.SetThreadExecutionState(0x80000000)
        k.CloseHandle(handle)
    print('Finished',pid,flush=True)


if __name__=='__main__':supervise(int(sys.argv[1]))
