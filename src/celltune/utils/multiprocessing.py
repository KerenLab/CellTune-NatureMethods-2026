import sys
import multiprocessing


def get_multiprocessing_context():
    """
    Returns the appropriate multiprocessing context based on the platform.
    """
    if sys.platform == "win32":
        return multiprocessing.get_context("spawn")

    if sys.platform == "darwin":
        # macOS
        if getattr(sys, "frozen", False):
            return multiprocessing.get_context("spawn")
        else:
            return multiprocessing.get_context("spawn")

    # Linux (frozen or not)
    return multiprocessing.get_context("fork")



def safe_close_pool(pool):
	"""
	Safely shuts down a multiprocessing Pool:
	1) close()  no more tasks
	2) join() allow graceful exit
	3) terminate() only if workers are still alive
	4) final join() to ensure cleanup
	"""
	if pool is None:
		return

	try:
		pool.close()
	except Exception:
		pass

	try:
		pool.join()
	except Exception:
		pass

	# If any workers are still alive, force terminate
	try:
		workers = getattr(pool, "_pool", [])
		if any(p.is_alive() for p in workers):
			print("safe_close_pool: Workers still alive → forcing terminate()")
			try:
				pool.terminate()
			except Exception:
				pass

			# One more join to finish terminating workers
			try:
				pool.join()
			except Exception:
				pass

	except Exception:
		pass