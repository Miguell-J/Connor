# ============================================================
# 12) FIM: espera o Drive sincronizar e desliga o runtime
# ============================================================
for _t in list(_UPLOAD_THREADS):
    _t.join()
print(f"Sessão: {session_hours():.2f} h" + (f" (~{session_hours() * CU_PER_HOUR:.0f} CU)" if CU_PER_HOUR else ""))
if AUTO_SHUTDOWN and IN_COLAB:
    from google.colab import drive, runtime
    print("Sincronizando o Drive e desligando o runtime...")
    drive.flush_and_unmount()
    runtime.unassign()
