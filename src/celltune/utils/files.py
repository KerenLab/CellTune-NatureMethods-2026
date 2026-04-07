import os
import json


# resolve path
def resolve_path(path):
	"""
	Resolve a path or .path virtual symlink.
	"""
	return resolve_virtual_symlink(path)


def resolve_virtual_symlink(p, recursive=True, must_exist=False, expect_dir=None, _seen=None):
	"""
	Resolve a path or .path virtual symlink.
	
	expect_dir:
		None  -> no expectation
		True  -> expect resolved path to be a directory
		False -> expect resolved path to be a file
	"""
	
	if _seen is None:
		_seen = set()
	
	p = os.path.abspath(p)
	
	# Not a .path file → validate and return
	if not p.endswith(".path"):
		if must_exist and not os.path.exists(p):
			raise FileNotFoundError(f"Path does not exist: {p}")
		if expect_dir is True and not os.path.isdir(p):
			raise NotADirectoryError(f"Expected directory: {p}")
		if expect_dir is False and not os.path.isfile(p):
			raise FileNotFoundError(f"Expected file: {p}")
		return p
	
	# Loop detection
	if p in _seen:
		raise RuntimeError(f"Loop detected while resolving: {p}")
	_seen.add(p)
	
	# Read .path file
	try:
		with open(p, "r", encoding="utf-8") as f:
			content = f.read().strip()
	except FileNotFoundError:
		raise FileNotFoundError(f".path file not found: {p}")
	
	# Try JSON first
	target = None
	try:
		obj = json.loads(content)
		if isinstance(obj, dict) and "target" in obj:
			target = obj["target"]
	except json.JSONDecodeError:
		pass
	
	# If not valid JSON, assume plain text
	if target is None:
		target = content
	
	# Resolve relative targets
	if not os.path.isabs(target):
		target = os.path.abspath(os.path.join(os.path.dirname(p), target))
	
	# Validation
	if must_exist and not os.path.exists(target):
		raise FileNotFoundError(f"Resolved target does not exist: {target}")
	
	if expect_dir is True and not os.path.isdir(target):
		raise NotADirectoryError(f"Resolved target is not a directory: {target}")
	
	if expect_dir is False and not os.path.isfile(target):
		raise FileNotFoundError(f"Resolved target is not a file: {target}")
	
	# Recursive resolution
	if recursive and target.endswith(".path"):
		return resolve_virtual_symlink(target, recursive=True,
			must_exist=must_exist, expect_dir=expect_dir, _seen=_seen)
	
	return target

