import sys, importlib.util
sys.argv = ["x", "--job", "5563637"]
spec = importlib.util.spec_from_file_location("ob", "scripts/occ_b0_summary.py")
ob = importlib.util.module_from_spec(spec); spec.loader.exec_module(ob)
ob.PAIR_SETS["7b_expand"] = [((1, 2048), (64, 1024)), ((32, 1024), (64, 1024)), ((1, 2048), (32, 1024))]
ob.PREDICTED_7B = {}
ob.main()
