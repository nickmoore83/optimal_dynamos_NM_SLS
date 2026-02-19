#= GOAL: Numerically optimize the magnetic field B for 
maximal dynamo growth while always using the optimal velocity field.
Try to visualize the vector fields in Matlab. =#

using MAT, DelimitedFiles
using Optim, BlackBoxOptim
using Distributions, Random
include("spectral_routines.jl")

rnd(x) = round(x, sigdigits=4)

#-------------------------------------------#
## IO ROUTINES
# Set the data folder for Veusz histograms.
data_folder() = "./Data/"

# Create a new folder, overwriting if it already exists.
function new_folder(folder::AbstractString)
	isdir(folder) ? rm(folder; recursive=true) : 0
	mkdir(folder)
end

# Write output to a text file; used for histogram data.
function write_data(file, header, data)
	output_file = string(data_folder(), file)
	open(output_file; write=true) do io
		write(io, header)
		writedlm(io, data)
	end
end

#---------- Make vector fields ----------#
# Write variables to a file for Matlab to read.
function write_matlab_vars(fvars; N=16, label="")
	x,y = get_xy_grid(N)
	Bfield = eval_modes(fvars.B_modes, N)
	ufield = eval_modes(fvars.u_opt_modes, N)

	# Write Matlab variables
	#matlab_file = matopen("Matlab/vfields_$(label).mat", "w")
	matlab_file = matopen("Matlab/vfields$(label).mat", "w")	
	write(matlab_file, "X", x)
	write(matlab_file, "Y", y)	
	write(matlab_file, "B1", Bfield[:,:,1])
	write(matlab_file, "B2", Bfield[:,:,2])
	write(matlab_file, "B3", Bfield[:,:,3])
	write(matlab_file, "u1", ufield[:,:,1])
	write(matlab_file, "u2", ufield[:,:,2])
	write(matlab_file, "u3", ufield[:,:,3])
	close(matlab_file)	
end

#-------------------------------------------#
# COMPUTATIONAL ROUTINES

# The distribution to use for sampling random u fields and maybe B too.
# The options are:
# 1. TDist(2): Tail decays like x^{-nu-1}; good default nu = 2 or 3
# 2. Laplace(0,1): Tail of e^(-abs(x))
# Others:
# Normal(0,1): Duh.
# Cauchy(0,1): Tail of 1/x^2, but redundant because same as TDist(3).
# LogNormal(0,1): Tail decay between exp and power; would need to randomize sign.
rdist() = TDist(3)


#= Make histogram data for a given B field by 
	 sampling random veloctiy fields. =#
function get_hist_data(nsamps::Int, fvars::FieldVars, weight)
	# Select random velocity fields with the same k_tuples as u_opt.
	k_tups = keys(fvars.u_opt_modes)	
	Mdot_vals = zeros(nsamps)
	println("Sampling v-fields for histogram.")
	n_accept = 0
	while n_accept < nsamps
		# Construct a random velocity field that is div-free.
		k_tups = [(0,0)]; v_hats = [zeros(ComplexF64,3)]
		for ((k1,k2), u_hat) in fvars.u_opt_modes
			if !((k1,k2) == (0,0))
				R1, R2 = rand(rdist(),2)
				th1, th2 = 2*pi*rand(2)
				z1, z2 = R1*exp(im*th1), R2*exp(im*th2)
				v_hat = divfree_mode(k1,k2,z1,z2)
				# Alternative approach: multiple u_opt_mode by random numbers.
				#v_hat = zeros(ComplexF64,3)
				#v_hat[1:2] = u_hat[1:2] * R1*exp(im*th1)
				#v_hat[3] = u_hat[3] * R2*exp(im*th2)
				push!(k_tups, (k1,k2))
				push!(v_hats, v_hat)
			end
		end
		v_modes = Dict(k_tups .=> v_hats)
		normalize_modes!(v_modes, weight=weight)

		# Compute Mdot for random velocity field.
		Mdot = get_Mdot(v_modes, fvars)	
		# Apply rejection sampling.
		x = Mdot/fvars.Mdot_opt
		prob_accept = exp( 2*(x^2-1) )
		#prob_accept = 1.0
		if rand() < prob_accept
			n_accept += 1
			Mdot_vals[n_accept] = Mdot
			n_accept%(nsamps÷10) == 0 ? println("Progress: $(n_accept/nsamps*100)%") : 0
		end
	end
	return Mdot_vals
end

#= Select a random B field and make histograms. =#
function run_ranB(;nsamps=10^5, ksq=2, weight=0.5, truncation=false, seed=0)
	# Set the overall seed for the random number generators.
	Random.seed!(seed)
	#-------------------------------------------#
	# Construct a random B field.
	k_tups = get_kset(ksq)
	n_coeffs_B = 4*length(k_tups) - 3
	B_coeffs_ran = rand(Normal(0,1), n_coeffs_B)
	fvars_ran = make_fvars(k_tups, B_coeffs_ran, truncation=truncation)
	Mdots_ranB = get_hist_data(nsamps, fvars_ran, weight)
	#-------------------------------------------#
	# Monitoring and troubleshooting
	println("\nksq=$(ksq), truncation=$(truncation)")
	println("The number of real coefficients in B is $(n_coeffs_B)")
	n_coeffs_v = (length(fvars_ran.u_opt_modes)-1) * 4
	println("The number of real coefficients in each v is $(n_coeffs_v)")
	println("\nFor the random B-field")	
	Mdot_large = maximum(abs.(Mdots_ranB))	
	println("Optimal Mdot = $(rnd(fvars_ran.Mdot_opt))")
	println("Largest random Mdot is $(rnd(100*Mdot_large/fvars_ran.Mdot_opt))% of optimal value")
	#-------------------------------------------#
	# Write data to output files.
	write_data("ranB_hist_data.txt", "# Mdots_ranB \n", Mdots_ranB)
	write_data("ranB_Mdot_opt.txt", "# Mdot_opt_ranB \n", fvars_ran.Mdot_opt)
	write_matlab_vars(fvars_ran)
end


#-------------------------------------------#
# OPTIMIZATION ROUTINES
#= What I believe is the optimal B field for ksq=1. =#
function get_ksq1_Bcoeffs(k_tups)
	B_coeffs = zeros(Float64, 0)
	for k_tup in k_tups
		if k_tup == (0,0)
			append!(B_coeffs, [0.5,0,0])
		elseif k_tup == (0,1)
			append!(B_coeffs, [0,0,0])
		elseif k_tup == (1,0)
			append!(B_coeffs, [0,sqrt(0.5),0])
		else
			append!(B_coeffs, [0,0,0,0])
		end
	end
	return B_coeffs
end

#= Test what I believe is the optimizing B-field for ksq=1. =#
function run_ksq1_optB(;nsamps = 10^5, weight=0.5, seed=0)
	# Set the overall seed for the random number generators.
	Random.seed!(seed)	
	k_tups = get_kset(1)
	B_coeffs = get_ksq1_Bcoeffs(k_tups)
	B_modes = make_B_modes(k_tups, B_coeffs)
	fvars = make_fvars(k_tups, B_modes; truncation=false)	
	
	#= 	Useful to remember how to shift modes
	x_shift = pi; y_shift = pi/2
	B_modes[(0,1)] = -sqrt(0.5)*[1,0,0] .* exp(im*y_shift)
	B_modes[(1,1)] = sqrt(0.25)*[0,0,1] .* exp(im*(x_shift + y_shift))
	B_modes[(1,-1)] = sqrt(0.25)*[0,0,1] .* exp(im*(x_shift - y_shift)) =#
	
	# Make histograms	
	Mdots_optB = get_hist_data(nsamps, fvars, weight)
	write_data("optB_hist_data.txt", "# Mdots_ranB \n", Mdots_optB)
	write_data("optB_Mdot_opt.txt", "# Mdot_opt_ranB Mdot_opt_optB \n", fvars.Mdot_opt)
	write_matlab_vars(fvars)	
	#-------------------------------------------#
	println("Norm of B = $(rnd(weighted_norm(B_modes, 1.0)))")
	println("Mdot_opt = $(rnd(fvars.Mdot_opt))")
	Mdot_large = maximum(abs.(Mdots_optB))	
	println("Largest random Mdot is $(rnd(100*Mdot_large/fvars.Mdot_opt))% of optimal value")	
	println("\nB_modes"); display(fvars.B_modes)
	println("\nu_opt_modes"); display(fvars.u_opt_modes)
end

#= Optimize the B field and make histograms. =#
function run_optB(;nsamps=10^5, ksq=2, weight=0.5, truncation=false, seed=0, n_starts=50, multistart=true)
	# Set the overall seed for the random number generators.
	Random.seed!(seed)	
	#-------------------------------------------#
	# Optimize the B field.
	k_tups = get_kset(ksq)
	n_coeffs_B = 4*length(k_tups) - 3	
	obj_fun(B_coeffs::Vector) = -make_fvars(k_tups, B_coeffs, truncation=truncation).Mdot_opt

	# 1. Optimize using Optim package.
	# Options for optimizer: NelderMead(), BFGS(), SimulatedAnnealing()
	# Could also set: iterations = 1000
	options = Optim.Options(f_tol = 1e-12,  x_tol = 1e-12)
	#options = Optim.Options()
	function optimize_B(B_coeffs0)
		result = optimize(obj_fun, B_coeffs0, NelderMead(), options)
		B_opt_coeffs = Optim.minimizer(result)
		return make_fvars(k_tups, B_opt_coeffs, truncation=truncation)
	end

	# 1A. Optimize using ksq=1 optimal B-field as initial.
	println("Running optimization with deterministic initialization.")	
	# Retrieve the deterministic IC and optionally perturb it.
	B_coeffs0 = get_ksq1_Bcoeffs(k_tups)
	B_coeffs0 .+= 0.05*rand(rdist(), n_coeffs_B)
	f_opt0 = optimize_B(B_coeffs0)

	# 1B. Optimize with multistart.
	println("Running optimization with multistart $(n_starts) times.\n")			
	Mdot_multi = 0.0
	f_opt_multi = []
	for i = 1:n_starts
		B_coeffs0 = rand(rdist(), n_coeffs_B)
		f_opt_temp = optimize_B(B_coeffs0)
		Mdot_opt_temp = f_opt_temp.Mdot_opt
		if Mdot_opt_temp > Mdot_multi
			f_opt_multi = f_opt_temp
			Mdot_multi = Mdot_opt_temp
			#println("Mdot_multi = $(rnd(Mdot_multi))")
		end
	end

	# 2. Optimize with BlackBox package for global optimization.
	#result2 = bboptimize(obj_fun, SearchRange = (-1.0, 1.0), NumDimensions = n_coeffs_B) 
	#B_opt2 = best_candidate(result2)
	#f_opt2 = make_fvars(k_tups, B_opt2, truncation=truncation)

	# Collect the optimized variables.
	multistart ? fvars_opt = f_opt_multi : fvars_opt = f_opt0
	Mdots_optB = get_hist_data(nsamps, fvars_opt, weight)
	# Compute the energy in the constant mode.
	Bmode0 = Dict((0,0) => fvars_opt.B_modes[(0,0)])
	M0 = weighted_norm(Bmode0, 1.0)^2

	#-------------------------------------------#	
	println("\nFor the optimal B-field")	
	println("Deterministic IC,  optimal Mdot = $(rnd(f_opt0.Mdot_opt))")
	println("Multistart IC,     optimal Mdot = $(rnd(f_opt_multi.Mdot_opt))")
	Mdot_large = maximum(abs.(Mdots_optB))	
	println("Largest random Mdot is $(rnd(100*Mdot_large/fvars_opt.Mdot_opt))% of optimal value.\n")
	println("The energy in the constant mode is $(rnd(M0))")
	#println("\nB_modes"); display(fvars_opt.B_modes)
	#println("\nu_opt_modes"); display(fvars_opt.u_opt_modes)
	#-------------------------------------------#	
	println("\nThe optimal B field is"); display(fvars_opt.B_modes)
	println("\nThe optimal u field is"); display(fvars_opt.u_opt_modes)
	#-------------------------------------------#
	# Write data to output files.
	write_data("optB_hist_data.txt", "# Mdots_ranB \n", Mdots_optB)
	write_data("optB_Mdot_opt.txt", "# Mdot_opt_ranB Mdot_opt_optB \n", fvars_opt.Mdot_opt)
	write_matlab_vars(f_opt0, label="1")
	write_matlab_vars(f_opt_multi, label="2")
end
#-------------------------------------------#


#run_ranB(nsamps=10^5, ksq=2, truncation=true, seed=0)
# ksq=1, seed=3
# ksq=2, seed=0

run_optB(nsamps=10^3, ksq=2, truncation=true, seed=0, n_starts=10, multistart=false)
#run_ksq1_optB(nsamps=10^5, seed=0)

