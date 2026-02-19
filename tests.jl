# August 2025
# Test routines.

include("spectral_routines.jl")

#= ksq is the maximum allowed value of k1^2+k2^2
	Good values are ksq = 2, 4, 5, 8, 9, ...
	For n modes, there are 4*n-2 real dof.
	For ksq=2, there are 4 modes and 14 real dof.
	For ksq=4, there are 6 modes and 22 real dof.
	For ksq=5, there are 10 modes and 38 real dof.
=#

# Test with vector field of form A = a0 + a1 * f(x,y)
# Tests the routines cross_modes, mean_dot, get_modes, eval_modes
function test_cross_dot(ksq=5, N=6)
	
	# Test the cross product 
	# (a0 + a1 f(x,y)) X (b0 + b1 g(x,y))
	function run_test(f,g)
		x,y = get_xy_grid(N)

		a0,a1,b0,b1 = [randn(Float64,3) for i=1:4]
		Avals,Bvals,AXB_exact = [zeros(N,N,3) for i=1:3]

		for i in 1:3
			Avals[:,:,i] = a0[i] .+ a1[i] * f.(x,y)
			Bvals[:,:,i] = b0[i] .+ b1[i] * g.(x,y)
		
			AXB_exact[:,:,i] = cross(a0,b0)[i] .+ 
								cross(a0,b1)[i] * g.(x,y) .+ 
								cross(a1,b0)[i] * f.(x,y) .+ 
								cross(a1,b1)[i] * f.(x,y).*g.(x,y)
		end

		# Cross product stuff.
		A_modes = get_modes(Avals, ksq)
		B_modes = get_modes(Bvals, ksq)
		AXB_modes = cross_modes(A_modes, B_modes)
		AXB_num = eval_modes(AXB_modes, N)

		# Dot product stuff.
		mean_dot_exact = dot(a0,b0) + dot(a1,b1)*mean(f.(x,y).*g.(x,y))
		mean_dot_num = mean_dot(A_modes, B_modes)

		#-------------------------------------------#
		# Troubleshooting
		#println("\nAXB_exact\n"); display(AXB_exact)
		#println("\nB_modes"); display(B_modes)
		#-------------------------------------------#

		@test Avals ≈ eval_modes(A_modes, N)
		@test Bvals ≈ eval_modes(B_modes, N)
		@test AXB_num ≈ AXB_exact
		@test mean_dot_num ≈ mean_dot_exact
	end


	# Test all of combinations of these functions.
	f1(x,y) = sin(x)
	f2(x,y) = cos(x)
	f3(x,y) = sin(y)
	f4(x,y) = cos(y)
	f5(x,y) = sin(x)*sin(y)
	f6(x,y) = sin(x)*cos(y)
	f7(x,y) = cos(x)*sin(y)
	f8(x,y) = cos(x)*cos(y)
	# wavenumber > 1
	f9(x,y)  = sin(2*x)
	f10(x,y) = cos(2*x)
	f11(x,y) = sin(2*y)
	f12(x,y) = cos(2*y)
	f13(x,y) = sin(2*x)*sin(y)
	f14(x,y) = cos(2*x)*sin(y)
	f15(x,y) = sin(x)*sin(2*y)
	f16(x,y) = sin(x)*cos(2*y)
	#fset = (f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13,f14,f15,f16)	# long list
	fset = (f1,f4, f5,f7 ,f13,f16)	# short list

	# Run the tests
	for f in fset
		for g in fset
			println("f=$(f), g=$(g)")
			run_test(f,g)
		end
	end
	println("All tests in test_cross_modes passed!")
end


# Taylor-Green vortex test for get_curl, remove_div, and other routines.
function Taylor_Green_test()
	
	# Construct a Taylor-Green vortex with coefficients A,B,C, wavenubmers a,b	
	function run_test(a,b)
		# Define the parameters ksq and N.
		ksq = a^2 + b^2
		N = 3*max(a,b)
		#= Note to self: The Nyquist frequency is 2*max(a,b) which resolves
		a cosine mode but not a sine mode due to aliasing.
		I therefore chose to multiply by 3/2, inspired by de-aliasing rule. =#

		# Define the grid and the functions.
		A,B,C = randn(3)
		x,y = get_xy_grid(N)	
		P = A * cos.(a*x) .* sin.(b*y)
		Py = A*b*cos.(a*x) .* cos.(b*y)
		Q = B * sin.(a*x) .* cos.(b*y)
		Qx = B*a*cos.(a*x) .* cos.(b*y)
		R = C * sin.(a*x) .* sin.(b*y)
		Rx = C*a*cos.(a*x) .* sin.(b*y)
		Ry = C*b*sin.(a*x) .* cos.(b*y)

		# Define the vector field and its curl.
		Fvals = zeros(N,N,3)
		Fvals[:,:,1] = P
		Fvals[:,:,2] = Q
		Fvals[:,:,3] = R
		curlF_exact = zeros(N,N,3)
		curlF_exact[:,:,1] = Ry
		curlF_exact[:,:,2] = -Rx
		curlF_exact[:,:,3] = Qx .- Py

		# Numerically compute the curl.
		F_modes = get_modes(Fvals, ksq)
		curlF_modes = get_curl(F_modes)
		curlF_num = eval_modes(curlF_modes,N)

		# Can also compute F X curlF
		F_cross_curlF_exact = zeros(N,N,3)
		F_cross_curlF_exact[:,:,1] = Q .* (Qx .- Py) .+ R .* Rx
		F_cross_curlF_exact[:,:,2] = R .* Ry .- P .* (Qx .- Py) 		
		F_cross_curlF_exact[:,:,3] = -P .* Rx .- Q .* Ry
		F_cross_curlF_num = eval_modes( cross_modes(F_modes, curlF_modes), N)

		# Test the remove_div routine.
		F_df = Fvals[:,:,:]
		term = (a*A+b*B)/(a^2+b^2)
		F_df[:,:,1] .+= -a*term * cos.(a*x) .* sin.(b*y)
		F_df[:,:,2] .+= -b*term * sin.(a*x) .* cos.(b*y)
		# Remove the div numerically.
		F_df_bad = eval_modes(F_modes, N)	# This should NOT work.
		F_df_num1 = eval_modes(remove_div!(F_modes), N)
		F_df_num2 = eval_modes(F_modes, N) # This should work bc remove_div! has been applied.
		#-------------------------------------------#
		# Troubleshooting
		#println("\n F_df\n"); display(F_df)
		#println("\n F_df_num\n"); display(F_df_num)
		#-------------------------------------------#
		#println("a=$(a), b=$(b)")
		@test curlF_num ≈ curlF_exact
		@test F_cross_curlF_num ≈ F_cross_curlF_exact
		@test F_df_num1 ≈ F_df
		@test F_df_num2 ≈ F_df	
		#@test F_df_bad ≈ F_df					
	end

	run_test(1,1); run_test(1,0); run_test(0,1); run_test(0,0)
	run_test(1,2); run_test(2,1); run_test(2,2)
	println("All tests in test_get_curl passed!")
end


# Test the weighted norm
# Uses function u = A + B sin(x) + C cos(x) + D sin(y) + E cos(y)
function test_weighted_norm(ksq=2,N=6)
	weight = rand()
	x,y = get_xy_grid(N)

	A,B,C,D,E = [randn(Float64,3) for i=1:5]
	uvals = zeros(N,N,3)
	for i in 1:3
		uvals[:,:,i] = A[i] .+ B[i]*sin.(x) .+ C[i]*cos.(x) .+
						D[i]*sin.(y) + E[i]*cos.(y)
	end
	mean_usq = dot(A,A)+0.5*dot(B,B)+0.5*dot(C,C)+0.5*dot(D,D)+0.5*dot(E,E)
	mean_omsq = 0.5*(B[2]^2+B[3]^2 + C[2]^2+C[3]^2 + D[1]^2+D[3]^2 + E[1]^2+E[3]^2)
	wnorm_exact = sqrt( 0.5*weight*mean_usq + 0.5*(1-weight)*mean_omsq )

	# Test the weighted norm is correct with random weight
	u_modes = get_modes(uvals,ksq)
	wnorm_num = weighted_norm(u_modes,weight)
	@test wnorm_exact ≈ wnorm_num
	# Test the mean_dot matches norm value with weight = 1.
	# Remember that Energy in the weighted norm is 0.5 times the usually 2-norm.
	@test 0.5*mean_dot(u_modes,u_modes) ≈ weighted_norm(u_modes,1.0)^2
	println("All tests in test_weighted_norm passed!")
end

# Test that the a randomly constructed field is div-free, mean-free, and normalized.
# Test that the two Mdot routines give the same result.
# Test that the optimal velocity field gives the larger Mdot.
function random_mode_test(ksq=5, N=6)
	# Perform a test for a Bfield with weight = 1.
	k_tups = get_kset(ksq)
	num_coeffs = 4*length(k_tups) - 3
	B_coeffs = randn(num_coeffs)
	B_modes = make_B_modes(k_tups, B_coeffs)

	# Can view the coefficient list and the modes.
	#println("coefficients: "); display(B_coeffs)
	#println("B modes: "); display(B_modes)
	
	# Confirm the field is div free already.
	A_modes = copy(B_modes)
	B_df_modes = remove_div!(A_modes)
	for (ktup,Bh) in B_modes
		@test Bh ≈ B_df_modes[ktup]
	end
	
	# Construct a random velocity field by calling make_B_modes
	# but with the appropriate modifications: mean = 0, weight = 0.5
	num_coeffs = 4*length(k_tups) - 3
	u_coeffs = randn(num_coeffs)
	u_modes = make_B_modes(k_tups, u_coeffs)
	u_modes[(0,0)] = zeros(ComplexF64,3)
	normalize_modes!(u_modes, weight=0.5)

	# The alternative form of Mdot:
	# Mdot = < B * curl(u X B) + Rm^-1 Lap B > with Rm^-1 = 0.
	function get_Mdot_alt(u_modes::Dict, B_modes::Dict)
		return mean_dot(B_modes, get_curl(cross_modes(u_modes, B_modes)))
	end
	
	# Test that get_Mdot and get_Mdot_alt give the same result for the 
	# randomly selected B and u fields.
	fvars = make_fvars(k_tups, B_coeffs; truncation=false)
	Mdot1 = get_Mdot(u_modes, fvars)
	Mdot2 = get_Mdot_alt(u_modes, B_modes)
	#println("Mdot = $(Mdot1)")

	# Test that they give the same result for the optimal velocity vield.
	u_opt_modes = opt_vel_solve(fvars.B_modes, fvars.j_modes)
	Mdot3 = fvars.Mdot_opt
	Mdot4 = get_Mdot_alt(u_opt_modes, B_modes)
	#println("Mdot = $(Mdot3)")

	# Compute the norm squared of the divergence.
	function norm2_div(A_modes::Dict)
		val = 0.
		for ((k1,k2), Ah) in A_modes
			val += abs2(k1*Ah[1]+k2*Ah[2])
		end
		return val
	end

	# Test mean-free and normalized.
	#@test B_modes[(0,0)] ≈ zeros(ComplexF64,3)
	@test weighted_norm(B_modes, 1.) ≈ 1.0	
	@test 0.5*mean_dot(B_modes, B_modes) ≈ 1.0
	@test weighted_norm(u_modes, 0.5) ≈ 1.0	
	@test weighted_norm(u_opt_modes, 0.5) ≈ 1.0		
	# Test that the Mdot methods match.
	@test Mdot1	≈ Mdot2
	@test Mdot3	≈ Mdot4
	# Test that the optimal u gives the larger Mdot.
	@test Mdot3 > Mdot1
	# Test that all vector fields are divergence free.
	@test norm2_div(B_modes) < eps(1.0)
	@test norm2_div(fvars.j_modes) < eps(1.0)
	@test norm2_div(u_modes) < eps(1.0)
	@test norm2_div(u_opt_modes) < eps(1.0)
	println("All tests in random_mode_test passed!")	
end


## Run all of the tests.
test_cross_dot()
Taylor_Green_test()
test_weighted_norm()
random_mode_test()
