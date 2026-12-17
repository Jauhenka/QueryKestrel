"""Trusted container-side supervisor; untrusted code runs in a filtered child."""
import base64
import ctypes
import errno
import json
import os
import resource
import signal
import stat
import sys
import traceback


def deny_process_network():
    lib=ctypes.CDLL('libseccomp.so.2', use_errno=True)
    lib.seccomp_init.argtypes=[ctypes.c_uint32]; lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p]; lib.seccomp_syscall_resolve_name.restype=ctypes.c_int
    lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]; lib.seccomp_rule_add.restype=ctypes.c_int
    lib.seccomp_load.argtypes=[ctypes.c_void_p]; lib.seccomp_load.restype=ctypes.c_int
    lib.seccomp_release.argtypes=[ctypes.c_void_p]
    ctx=lib.seccomp_init(0x7fff0000)
    if not ctx: raise RuntimeError('SECCOMP_INIT_FAILED')
    for name in ('execve','execveat','fork','vfork','clone','clone3','socket','socketpair','kill','tkill','tgkill','ptrace','process_vm_readv','process_vm_writev','unshare','setns','mount','umount2'):
        nr=lib.seccomp_syscall_resolve_name(name.encode())
        if nr >= 0 and lib.seccomp_rule_add(ctx,0x00050000 | errno.EPERM,nr,0): raise RuntimeError('SECCOMP_RULE_FAILED')
    if lib.seccomp_load(ctx): raise RuntimeError('SECCOMP_LOAD_FAILED')
    lib.seccomp_release(ctx)


def main():
    req=json.load(sys.stdin); limits=req['limits']
    os.mkdir('/work/inputs'); os.mkdir('/work/outputs')
    for item in req['inputs']:
        # Names and identifiers were validated by the host; do not trust them here either.
        name=item['id']+'_'+item['filename']
        if '/' in name or '\\' in name or '..' in name: raise ValueError('INVALID_INPUT')
        with open('/work/inputs/'+name,'xb') as f: f.write(base64.b64decode(item['data'],validate=True))
    pid=os.fork()
    if pid==0:
        try:
            for n,fn in ((1,'/tmp/stdout'),(2,'/tmp/stderr')):
                fd=os.open(fn,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600); os.dup2(fd,n); os.close(fd)
            resource.setrlimit(resource.RLIMIT_FSIZE,(2*1024*1024,2*1024*1024))
            deny_process_network()
            exec(compile(req['code'],'<generated>','exec'),{'__name__':'__main__'})
            sys.stdout.flush(); sys.stderr.flush()
        except BaseException:
            traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
        os._exit(0)
    _,status=os.waitpid(pid,0)
    result={'status':'SUCCESS' if os.waitstatus_to_exitcode(status)==0 else 'RUNTIME_ERROR','exit_code':os.waitstatus_to_exitcode(status),'artifacts':[]}
    for stream in ('stdout','stderr'):
        try:
            with open('/tmp/'+stream,'rb') as f: data=f.read(limits['max_output_bytes']+1)
        except FileNotFoundError: data=b''
        result[stream]=data[:limits['max_output_bytes']].decode('utf-8','replace'); result[stream+'_truncated']=len(data)>limits['max_output_bytes']
    if result['stdout_truncated'] or result['stderr_truncated']: result['status']='OUTPUT_LIMIT_EXCEEDED'
    if 'SyntaxError:' in result['stderr']: result['status']='SYNTAX_ERROR'
    if 'ModuleNotFoundError:' in result['stderr']: result['status']='MISSING_DEPENDENCY'
    total=0
    for entry in os.scandir('/work/outputs'):
        s=entry.stat(follow_symlinks=False)
        if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or s.st_size>limits['max_artifact_bytes'] or len(result['artifacts'])>=40:
            result['status']='ARTIFACT_VALIDATION_FAILURE'; continue
        total+=s.st_size
        if total>limits['max_workspace_bytes']: result['status']='ARTIFACT_VALIDATION_FAILURE'; break
        fd=os.open(entry.path,os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,'rb') as f: data=f.read(limits['max_artifact_bytes']+1)
        result['artifacts'].append({'filename':entry.name,'data':base64.b64encode(data).decode()})
    print(json.dumps(result),flush=True)


if __name__=='__main__': main()
