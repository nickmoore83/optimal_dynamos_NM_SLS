
using StatProfilerHTML
using BenchmarkTools

include("spectral_routines.jl")
#include("optimize_growth.jl")

rnd(x) = round(x, sigdigits=3)

#------------------------------------------------------------------------#
## OLD ROUTINES
#= These old routines update dictionary of w_modes incrementally, 
 which can be slow. =#
function include_old!(k_tup, w_hat, w_modes)
	if k_tup in keys(w_modes)
		w_modes[k_tup] = w_modes[k_tup] .+ w_hat[:]
	else
		w_modes[k_tup] = w_hat[:]
	end
end

# Compute the cross product of u and v in spectral space using dictionaries.
function cross_old(u_modes::Dict, v_modes::Dict)
	# Initialize a dictionary for the cross product: w = u X v
	w_modes = Dict()

	# Loop over all Fourier components of u and v to compute the cross product.
	# (u + conj(u)) X (v + conj(v))
	for ((n1,n2), uh) in u_modes
		for ((m1,m2), vh) in v_modes

			# The first terms: u X v
			(k1,k2) = (n1+m1, n2+m2)
			wh = cross(uh,vh)
			include_old!((k1,k2), wh, w_modes)

			# The conjugate terms: u X conj(v) 
			(k1,k2) = (n1-m1, n2-m2)
			wh = cross(uh,conj(vh))
			# If (k1,k2) lies in the left half plane or lower imaginary strip, 
			# include the computed term in the (-k1,-k2) mode using the conjugate property.
			if k1<0 || (k1==0 && k2<0)
				(k1,k2) = (-k1,-k2)
				wh = conj(wh)
			end
			include_old!((k1,k2), wh, w_modes)
		end
	end
	#= Remove the imaginary part of (0,0) mode because it would be removed 
	when complex conjugate is added. =#
	w_modes[(0,0)] = real.(w_modes[(0,0)]) .+ 0*im
	return w_modes
end

# Compute the main form of Mdot:
# Mdot = - < u * (j X B) - Rm^-1 |j|^2> with Rm^-1 = 0.
function get_Mdot_old(u_modes::Dict, fvars::FieldVars)
	return -mean_dot(u_modes, cross_old(fvars.j_modes, fvars.B_modes))
end

#------------------------------------------------------------------------#
# PROFILE TEST: Get Mdot for multiple samples
function profile_test(;nsamps::Int=10^4, ksq::Int=2, old::Bool=false)	
	k_tups = get_kset(ksq)
	n_coeffs = 4*length(k_tups) - 6
	B_coeffs = randn(n_coeffs)
	fvars = make_fvars(k_tups, B_coeffs, truncation=true)

	Mdots = []
	old ? get_Mdot_used = get_Mdot_old : get_Mdot_used = get_Mdot
	for n in 1:nsamps
		v_coeffs = randn(n_coeffs)	
		v_modes = construct_modes(k_tups, v_coeffs)
		Mdot = get_Mdot_used(v_modes, fvars)
		push!(Mdots, Mdot)
	end
	return Mdots
end

#= SPEED TEST: Confirm that the old method of incrementally 
 updating dictionary in cross_modes is indeed slower.=#
function speed_test(;nsamps::Int=500, ksq::Int=2)
	t_old = @belapsed(test(nsamps=nsamps, ksq=ksq, old=true))
	t_new = @belapsed(test(nsamps=nsamps, ksq=ksq))
	println("speedup = $(rnd(t_old/t_new))")
end

#------------------------------------------------------------------------#
# RUN THE TESTS

profile_test()
@profilehtml profile_test(nsamps=10^4, ksq=2, old=false)

speed_test(ksq=4)

